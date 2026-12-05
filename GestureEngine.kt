package com.emery.reelsgesture

import com.google.mediapipe.tasks.components.containers.Category
import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.vision.gesturerecognizer.GestureRecognizerResult
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class GestureEngine(
    private val onPrewarmSaveCheck: () -> Unit,
    private val onReelsAction: (ReelsAction, GestureAlert) -> Unit
) {

    private data class Sample(
        val t: Long,
        val palmY: Float,
        val palmLen: Float,
        val idxExt: Boolean,
        val otherCurledCount: Int,
        val palmOpenFacing: Boolean,
        val avgTipRatio: Float,
        val fourCurled: Boolean
    )

    private class HandTrack {
        val samples = ArrayDeque<Sample>(48)
        var flickDownLatched = false
        var flickUpLatched = false
        var blockUpUntil = 0L
        var blockDownUntil = 0L

        var palmArmedAt = 0L
        var armedPeakRatio = 0f
        var fistCooldownUntil = 0L
        var lastSavePrewarmAt = 0L

        var thumbUpLatched = false
        var lastThumbUpSeen = 0L
        var likeCooldownUntil = 0L

        var victoryLatched = false
        var lastVictorySeen = 0L
        var playPauseCooldownUntil = 0L
    }

    private val tracks = mutableMapOf<String, HandTrack>()
    private var totalCount = 0
    @Volatile var latestAlert: GestureAlert? = null

    private var handednessMethodCached: java.lang.reflect.Method? = null
    private var handednessResolved = false

    @Suppress("UNCHECKED_CAST")
    private fun extractHandedness(result: GestureRecognizerResult): List<List<Category>> {
        if (!handednessResolved) {
            handednessMethodCached = result.javaClass.methods.firstOrNull {
                it.name == "handednesses" || it.name == "handedness"
            }
            handednessResolved = true
        }
        return try {
            (handednessMethodCached?.invoke(result) as? List<List<Category>>) ?: emptyList()
        } catch (_: Throwable) {
            emptyList()
        }
    }

    fun process(
        result: GestureRecognizerResult,
        nowMs: Long,
        inferenceMs: Long,
        delegateName: String,
        frameW: Int,
        frameH: Int,
        computeFullTelemetry: Boolean
    ): TelemetryFrame {
        val lmLists = result.landmarks()
        val wlmLists = result.worldLandmarks()
        val gestLists = result.gestures()
        val handLists = extractHandedness(result)

        val telemetries = ArrayList<HandTelemetry>(if (computeFullTelemetry) lmLists.size else 0)

        for (i in lmLists.indices) {
            val lms = lmLists[i]
            if (lms.size < 21) continue
            val wlms = if (i < wlmLists.size && wlmLists[i].size >= 21) wlmLists[i] else null
            val topGest = gestLists.getOrNull(i)?.firstOrNull()
            val topHand = handLists.getOrNull(i)?.firstOrNull()

            val handLabel = topHand?.categoryName() ?: if (i == 0) "Right" else "Left"
            val handScore = topHand?.score() ?: 0.99f
            val handIdx = topHand?.index() ?: i
            val gestName = topGest?.categoryName() ?: "None"
            val gestScore = topGest?.score() ?: 0f

            val wrist = lms[0]
            val idxMcp = lms[5]
            val midMcp = lms[9]
            val pnkMcp = lms[17]

            val palmLen = max(0.045f, hypot(midMcp.x() - wrist.x(), midMcp.y() - wrist.y()))
            val palmY = (wrist.y() + idxMcp.y() + midMcp.y() + pnkMcp.y()) * 0.25f

            val ext = BooleanArray(5)
            val thmTipPnk = dist3(lms[4], pnkMcp)
            val thmIpPnk = max(1e-4f, dist3(lms[3], pnkMcp))
            ext[0] = (thmTipPnk / thmIpPnk) > 1.14f

            val tipIds = intArrayOf(8, 12, 16, 20)
            val pipIds = intArrayOf(6, 10, 14, 18)
            var sumTipRatio = 0f
            var openFourCount = 0
            for (f in 0..3) {
                val dTip = dist3(lms[tipIds[f]], wrist)
                val dPip = max(1e-4f, dist3(lms[pipIds[f]], wrist))
                val isExt = (dTip / dPip) > 1.16f
                ext[f + 1] = isExt
                if (isExt) openFourCount++
                sumTipRatio += dTip / palmLen
            }
            val avgTipRatio = sumTipRatio * 0.25f

            val otherCurledCount = (if (!ext[2]) 1 else 0) + (if (!ext[3]) 1 else 0) + (if (!ext[4]) 1 else 0)
            val fourCurled = !ext[1] && !ext[2] && !ext[3] && !ext[4]

            val knuckleSpread = hypot(idxMcp.x() - pnkMcp.x(), idxMcp.y() - pnkMcp.y()) / palmLen
            val palmOpenFacing = gestName == "Open_Palm" ||
                (openFourCount >= 4 && avgTipRatio > 1.48f && knuckleSpread > 0.38f)

            val track = tracks.getOrPut(handLabel) { HandTrack() }
            if (track.samples.isNotEmpty() && nowMs - track.samples.last().t > 380L) {
                track.samples.clear()
            }
            val sample = Sample(
                t = nowMs,
                palmY = palmY,
                palmLen = palmLen,
                idxExt = ext[1],
                otherCurledCount = otherCurledCount,
                palmOpenFacing = palmOpenFacing,
                avgTipRatio = avgTipRatio,
                fourCurled = fourCurled
            )
            track.samples.addLast(sample)
            while (track.samples.size > 40 || (track.samples.isNotEmpty() && nowMs - track.samples.first().t > 900L)) {
                track.samples.removeFirst()
            }

            evaluateHandGestures(track, sample, handLabel, gestName, gestScore, nowMs)

            if (computeFullTelemetry) {
                var minX = 1f
                var maxX = 0f
                var minY = 1f
                var maxY = 0f
                val normVecs = ArrayList<Vec3>(21)
                for (lm in lms) {
                    minX = min(minX, lm.x())
                    maxX = max(maxX, lm.x())
                    minY = min(minY, lm.y())
                    maxY = max(maxY, lm.y())
                    normVecs.add(Vec3(lm.x(), lm.y(), lm.z()))
                }
                val worldVecs = ArrayList<Vec3>(21)
                if (wlms != null) {
                    for (w in wlms) worldVecs.add(Vec3(w.x(), w.y(), w.z()))
                } else {
                    for (v in normVecs) worldVecs.add(v)
                }
                val pinch2D = hypot(lms[4].x() - lms[8].x(), lms[4].y() - lms[8].y())
                val pinch3DCm = if (wlms != null) dist3W(wlms[4], wlms[8]) * 100f else pinch2D * 25f
                val spreadCm = if (wlms != null) {
                    dist3W(wlms[4], wlms[20]) * 100f
                } else {
                    hypot(lms[4].x() - lms[20].x(), lms[4].y() - lms[20].y()) * 25f
                }
                val rollDeg = Math.toDegrees(
                    atan2((pnkMcp.y() - idxMcp.y()).toDouble(), (pnkMcp.x() - idxMcp.x()).toDouble())
                ).toFloat()

                telemetries.add(
                    HandTelemetry(
                        handedness = handLabel,
                        handednessScore = handScore,
                        handIndex = handIdx,
                        categoryName = gestName,
                        categoryScore = gestScore,
                        normLandmarks = normVecs,
                        worldLandmarks = worldVecs,
                        bboxW = maxX - minX,
                        bboxH = maxY - minY,
                        pinch2D = pinch2D,
                        pinch3DCm = pinch3DCm,
                        isPinching = pinch2D < palmLen * 0.34f,
                        palmRollDeg = rollDeg,
                        spreadCm = spreadCm,
                        fingerExtended = ext
                    )
                )
            }
        }

        val alert = latestAlert?.takeIf { nowMs - it.timestampMs <= 1250L }
        return TelemetryFrame(
            mode = ControlMode.HAND,
            hands = telemetries,
            face = null,
            inferenceMs = inferenceMs,
            delegateName = delegateName,
            frameWidth = frameW,
            frameHeight = frameH,
            activeAlert = alert
        )
    }

    private fun evaluateHandGestures(
        track: HandTrack,
        cur: Sample,
        hand: String,
        gestName: String,
        gestScore: Float,
        now: Long
    ) {
        var refFlick: Sample? = null
        for (i in track.samples.size - 2 downTo 0) {
            val s = track.samples[i]
            val dt = now - s.t
            if (dt in 24L..120L) {
                refFlick = s
                if (dt >= 55L) break
            } else if (dt > 120L) {
                break
            }
        }

        var palmSpeedNorm = 0f
        if (refFlick != null) {
            val dtSec = (now - refFlick.t) / 1000f
            val dyNorm = (cur.palmY - refFlick.palmY) / cur.palmLen
            val vyNorm = dyNorm / dtSec
            palmSpeedNorm = abs(vyNorm)

            if (palmSpeedNorm < 1.15f) {
                track.flickDownLatched = false
                track.flickUpLatched = false
            }

            val idxRecentlyExtended = cur.idxExt || track.samples.any { now - it.t <= 130L && it.idxExt }
            val pointerPoseValid = idxRecentlyExtended && cur.otherCurledCount >= 2

            // 1. POINTER FLICK DOWN -> Scroll 1 Reel UP (older reel)
            if (pointerPoseValid &&
                !track.flickDownLatched &&
                now >= track.blockDownUntil &&
                dyNorm > 0.21f &&
                vyNorm > 3.15f
            ) {
                track.flickDownLatched = true
                track.blockDownUntil = now + 310L
                track.blockUpUntil = now + 520L
                emit("POINTER FLICK DOWN · REEL UP", hand, ReelsAction.SCROLL_OLD_UP, now)
                return
            }

            // 2. POINTER FLICK UP -> Scroll 1 Reel DOWN (newer reel)
            if (pointerPoseValid &&
                !track.flickUpLatched &&
                now >= track.blockUpUntil &&
                dyNorm < -0.21f &&
                vyNorm < -3.15f
            ) {
                track.flickUpLatched = true
                track.blockUpUntil = now + 310L
                track.blockDownUntil = now + 520L
                emit("POINTER FLICK UP · REEL DOWN", hand, ReelsAction.SCROLL_NEW_DOWN, now)
                return
            }
        }

        // 3. PALM TO FIST (Mid-curl velocity trigger -> Save/Unsave)
        if (cur.palmOpenFacing) {
            if (now - track.lastSavePrewarmAt > 900L) {
                track.lastSavePrewarmAt = now
                onPrewarmSaveCheck()
            }
            track.palmArmedAt = now
            track.armedPeakRatio = max(track.armedPeakRatio, cur.avgTipRatio)
        }
        if (track.palmArmedAt > 0L && now - track.palmArmedAt <= 600L && now >= track.fistCooldownUntil) {
            val prevCurl = track.samples.lastOrNull { now - it.t in 25L..110L }
            val curlRate = if (prevCurl != null) {
                (cur.avgTipRatio - prevCurl.avgTipRatio) / ((now - prevCurl.t) / 1000f)
            } else 0f

            val midCurlTrigger = cur.avgTipRatio < 1.38f &&
                cur.avgTipRatio < track.armedPeakRatio * 0.85f &&
                curlRate < -1.80f
            val completedFistTrigger = (gestName == "Closed_Fist" && gestScore >= 0.50f) ||
                (cur.fourCurled && cur.avgTipRatio < 1.29f)

            if (midCurlTrigger || completedFistTrigger) {
                track.palmArmedAt = 0L
                track.armedPeakRatio = 0f
                track.fistCooldownUntil = now + 620L
                emit("PALM TO FIST · SAVE / UNSAVE", hand, ReelsAction.SAVE_AND_RETURN, now)
                return
            }
        } else if (track.palmArmedAt > 0L && now - track.palmArmedAt > 600L) {
            track.palmArmedAt = 0L
            track.armedPeakRatio = 0f
        }

        // 4. Default Pack: Thumb_Up -> Like
        if (gestName == "Thumb_Up" && gestScore >= 0.58f && palmSpeedNorm < 2.6f) {
            track.lastThumbUpSeen = now
            if (!track.thumbUpLatched && now >= track.likeCooldownUntil) {
                track.thumbUpLatched = true
                track.likeCooldownUntil = now + 500L
                emit("THUMB_UP · LIKE REEL", hand, ReelsAction.LIKE_REEL, now)
                return
            }
        } else if (track.thumbUpLatched && now - track.lastThumbUpSeen > 220L) {
            track.thumbUpLatched = false
        }

        // 5. Default Pack: Victory -> Pause / Unpause
        if (gestName == "Victory" && gestScore >= 0.58f && palmSpeedNorm < 2.6f) {
            track.lastVictorySeen = now
            if (!track.victoryLatched && now >= track.playPauseCooldownUntil) {
                track.victoryLatched = true
                track.playPauseCooldownUntil = now + 450L
                emit("VICTORY · PLAY / PAUSE", hand, ReelsAction.TOGGLE_PLAY_PAUSE, now)
                return
            }
        } else if (track.victoryLatched && now - track.lastVictorySeen > 220L) {
            track.victoryLatched = false
        }
    }

    private fun emit(label: String, hand: String, action: ReelsAction, now: Long) {
        totalCount += 1
        val alert = GestureAlert(label, hand.uppercase(), action, totalCount, now)
        latestAlert = alert
        onReelsAction(action, alert)
    }

    private fun dist3(a: NormalizedLandmark, b: NormalizedLandmark): Float {
        val dx = a.x() - b.x()
        val dy = a.y() - b.y()
        val dz = a.z() - b.z()
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    private fun dist3W(a: Landmark, b: Landmark): Float {
        val dx = a.x() - b.x()
        val dy = a.y() - b.y()
        val dz = a.z() - b.z()
        return sqrt(dx * dx + dy * dy + dz * dz)
    }
}
