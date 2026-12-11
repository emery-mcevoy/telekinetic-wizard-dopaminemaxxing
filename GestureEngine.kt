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
    private val getCurrentSheetState: () -> SheetState,
    private val onPrewarmSheetCheck: () -> Unit,
    private val onPrewarmSaveCheck: () -> Unit,
    private val onReelsAction: (ReelsAction, GestureAlert) -> Unit
) {

    private data class Sample(
        val t: Long,
        val palmY: Float,
        val pointerY: Float,
        val pointerRelY: Float,
        val palmLen: Float,
        val isPointerPose: Boolean,
        val palmOpenFacingCam: Boolean,
        val backHandTogetherPose: Boolean,
        val isPhonePose: Boolean,
        val isClosedFistPose: Boolean,
        val isThumbUpPose: Boolean,
        val avgTipRatio: Float,
        val fourCurled: Boolean
    )

    private class HandTrack {
        val samples = ArrayDeque<Sample>(48)
        var flickDownLatched = false
        var flickUpLatched = false
        var sameDirDownCooldownUntil = 0L
        var sameDirUpCooldownUntil = 0L

        var palmArmedAt = 0L
        var armedPeakRatio = 0f
        var saveCooldownUntil = 0L
        var lastSavePrewarmAt = 0L

        var fistHoldStartAt = 0L
        var fistFiredForHold = false
        var fistConsumedBySave = false
        var lastFistSeenAt = 0L

        var phonePoseStartAt = 0L
        var phonePoseLatched = false
        var lastPhoneSeenAt = 0L
        var phoneCooldownUntil = 0L

        var backHandStartAt = 0L
        var backHandLatched = false
        var lastBackHandSeenAt = 0L
        var backHandCooldownUntil = 0L
        var lastSheetPrewarmAt = 0L

        var thumbUpLatched = false
        var thumbSendHoldStartAt = 0L
        var thumbSendFired = false
        var lastThumbUpSeen = 0L
        var likeCooldownUntil = 0L

        var victoryLatched = false
        var lastVictorySeen = 0L
        var playPauseCooldownUntil = 0L
    }

    private val tracks = mutableMapOf<String, HandTrack>()
    private var totalCount = 0
    @Volatile var latestAlert: GestureAlert? = null

    // 1. Strict 0.75-second opposite-direction scroll buffer timer
    private var ignoreScrollDownUntil = 0L
    private var ignoreScrollUpUntil = 0L

    // 2. Strict 0.50-second post-save lockout on 2x-speed fist hold
    private var ignoreDoubleSpeedUntil = 0L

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
        val activeSheet = getCurrentSheetState()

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

            val pointerY = lms[8].y() * 0.75f + lms[7].y() * 0.25f
            val pointerRelY = pointerY - idxMcp.y()

            // Per-finger extension states (2D/normalized + 3D world bone-chain straightness)
            val ext = BooleanArray(5)
            val thmTipPnk = dist3(lms[4], pnkMcp)
            val thmIpPnk = max(1e-4f, dist3(lms[3], pnkMcp))
            val thmTipIdxMcp = hypot(lms[4].x() - idxMcp.x(), lms[4].y() - idxMcp.y()) / palmLen
            val thmTipIdxPip = hypot(lms[4].x() - lms[6].x(), lms[4].y() - lms[6].y()) / palmLen
            ext[0] = (thmTipPnk / thmIpPnk) > 1.11f ||
                (dist3(lms[4], wrist) > dist3(lms[2], wrist) * 1.14f && thmTipIdxMcp > 0.36f)

            val mcpIds = intArrayOf(5, 9, 13, 17)
            val pipIds = intArrayOf(6, 10, 14, 18)
            val dipIds = intArrayOf(7, 11, 15, 19)
            val tipIds = intArrayOf(8, 12, 16, 20)

            var sumTipRatio = 0f
            var openFourCount = 0
            val straight3D = BooleanArray(4)
            val tipPipRatios = FloatArray(4)

            for (f in 0..3) {
                val dTip = dist3(lms[tipIds[f]], wrist)
                val dPip = max(1e-4f, dist3(lms[pipIds[f]], wrist))
                val ratio = dTip / dPip
                tipPipRatios[f] = ratio
                val normExt = ratio > 1.13f

                val worldStraight = if (wlms != null) {
                    val m = wlms[mcpIds[f]]
                    val p = wlms[pipIds[f]]
                    val d = wlms[dipIds[f]]
                    val t = wlms[tipIds[f]]
                    val chain = max(1e-4f, dist3W(m, p) + dist3W(p, d) + dist3W(d, t))
                    val direct = dist3W(m, t)
                    val wWrist = wlms[0]
                    (direct / chain) > 0.76f && dist3W(t, wWrist) > dist3W(p, wWrist) * 1.02f
                } else {
                    normExt
                }

                straight3D[f] = worldStraight
                val isExt = normExt || worldStraight
                ext[f + 1] = isExt
                if (isExt) openFourCount++
                sumTipRatio += dTip / palmLen
            }
            val avgTipRatio = sumTipRatio * 0.25f

            val idxCurled = !ext[1] && tipPipRatios[0] < 1.10f
            val midCurled = !ext[2] && tipPipRatios[1] < 1.10f
            val rngCurled = !ext[3] && tipPipRatios[2] < 1.10f
            val pnkCurled = !ext[4] && tipPipRatios[3] < 1.10f
            val otherCurledCount = (if (!ext[2]) 1 else 0) + (if (!ext[3]) 1 else 0) + (if (!ext[4]) 1 else 0)
            val fourCurled = !ext[1] && !ext[2] && !ext[3] && !ext[4]

            // Palm vs Back-of-Hand camera orientation (rotation-invariant 2D cross product)
            // Verified against Emery's front-camera telemetry recordings:
            //   MediaPipe "Right": Palm facing camera -> normCrossZ < 0; Back of hand facing camera -> normCrossZ > 0
            //   MediaPipe "Left":  Palm facing camera -> normCrossZ > 0; Back of hand facing camera -> normCrossZ < 0
            val v1x = idxMcp.x() - wrist.x()
            val v1y = idxMcp.y() - wrist.y()
            val v2x = pnkMcp.x() - wrist.x()
            val v2y = pnkMcp.y() - wrist.y()
            val crossZ = v1x * v2y - v1y * v2x
            val normCrossZ = crossZ / (palmLen * palmLen)

            val isLeft = handLabel.equals("Left", ignoreCase = true)
            val palmFacingCam = if (isLeft) normCrossZ > 0.08f else normCrossZ < -0.08f
            val backOfHandFacingCam = if (isLeft) normCrossZ < -0.09f else normCrossZ > 0.09f

            val knuckleWidth = max(0.030f, hypot(idxMcp.x() - pnkMcp.x(), idxMcp.y() - pnkMcp.y()))

            // 1. Hand Phone Gesture (🤙 Thumb + Pinky extended, Index + Middle + Ring folded)
            val pinkyExtended = ext[4] || tipPipRatios[3] > 1.09f
            val thumbStickingOut = ext[0] || thmTipIdxMcp > 0.38f || thmTipIdxPip > 0.36f
            val middleThreeFolded = !ext[1] && !ext[2] && !ext[3]
            val thumbPinkySpanRatio = hypot(lms[4].x() - lms[20].x(), lms[4].y() - lms[20].y()) / palmLen
            val isPhonePose = thumbStickingOut && pinkyExtended && middleThreeFolded && thumbPinkySpanRatio > 0.68f

            // 2. Back-of-Hand Open with All Fingers Extended & Together (Comments toggle)
            val allFourOpen = openFourCount >= 4 && avgTipRatio > 1.34f
            val outerTipWidth = hypot(lms[8].x() - lms[20].x(), lms[8].y() - lms[20].y())
            val gap8_12 = hypot(lms[8].x() - lms[12].x(), lms[8].y() - lms[12].y())
            val gap12_16 = hypot(lms[12].x() - lms[16].x(), lms[12].y() - lms[16].y())
            val gap16_20 = hypot(lms[16].x() - lms[20].x(), lms[16].y() - lms[20].y())
            val maxAdjGap = max(gap8_12, max(gap12_16, gap16_20))
            val fingersTogether = (outerTipWidth / knuckleWidth) <= 1.65f && (maxAdjGap / palmLen) <= 0.68f
            val thumbNotFoldedIntoFist = dist3(lms[4], wrist) > dist3(lms[2], wrist) * 1.05f
            val backHandTogetherPose = backOfHandFacingCam && allFourOpen && fingersTogether && thumbNotFoldedIntoFist

            // Palm Open Facing Camera (for Palm-to-Fist Save — strictly requires palmFacingCam, never triggers on back of hand!)
            val palmOpenFacingCam = palmFacingCam && !backHandTogetherPose &&
                (gestName == "Open_Palm" || (openFourCount >= 4 && avgTipRatio > 1.44f && (knuckleWidth / palmLen) > 0.34f))

            // 3. Thumb-Up Pose (classifier OR geometric thumb pointing clearly upward with 4 curled fingers)
            val geometricThumbUp = fourCurled &&
                !isPhonePose &&
                (lms[4].y() < lms[3].y() - 0.015f) &&
                (lms[4].y() < idxMcp.y() - 0.03f) &&
                (thmTipIdxPip > 0.34f)
            val isThumbUpPose = !isPhonePose &&
                ((gestName == "Thumb_Up" && gestScore >= 0.48f) || geometricThumbUp)

            // 4. Pointer Finger Pose (upright OR foreshortened pointing roughly toward camera)
            val pointerRoughlyFacingCam = lms[8].z() <= (idxMcp.z() + 0.085f)
            val idxExtendedAnyAngle = ext[1] || straight3D[0] || (gestName == "Pointing_Up" && gestScore >= 0.38f)
            val isPointerPose = idxExtendedAnyAngle &&
                otherCurledCount >= 2 &&
                !isPhonePose &&
                !backHandTogetherPose &&
                !isThumbUpPose &&
                gestName != "Victory" &&
                pointerRoughlyFacingCam

            // 5. Closed Fist Pose (for 0.5s 2x-speed hold)
            //    Allows thumb to rest naturally over curled fingers — only excludes true Thumb_Up & Phone pose!
            val thumbNotStickingWayOut = thmTipIdxPip < 0.48f || (gestName == "Closed_Fist" && gestScore >= 0.42f)
            val isClosedFistPose = !isThumbUpPose && !isPhonePose && !isPointerPose && !backHandTogetherPose &&
                ((gestName == "Closed_Fist" && gestScore >= 0.40f) ||
                    (fourCurled && avgTipRatio < 1.36f && thumbNotStickingWayOut))

            val track = tracks.getOrPut(handLabel) { HandTrack() }
            if (track.samples.isNotEmpty() && nowMs - track.samples.last().t > 380L) {
                track.samples.clear()
            }

            val sample = Sample(
                t = nowMs,
                palmY = palmY,
                pointerY = pointerY,
                pointerRelY = pointerRelY,
                palmLen = palmLen,
                isPointerPose = isPointerPose,
                palmOpenFacingCam = palmOpenFacingCam,
                backHandTogetherPose = backHandTogetherPose,
                isPhonePose = isPhonePose,
                isClosedFistPose = isClosedFistPose,
                isThumbUpPose = isThumbUpPose,
                avgTipRatio = avgTipRatio,
                fourCurled = fourCurled
            )
            track.samples.addLast(sample)
            while (track.samples.size > 40 || (track.samples.isNotEmpty() && nowMs - track.samples.first().t > 900L)) {
                track.samples.removeFirst()
            }

            evaluateHandGestures(track, sample, handLabel, gestName, gestScore, activeSheet, nowMs)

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

                val holdStatus = when {
                    activeSheet == SheetState.SEND && track.thumbSendHoldStartAt > 0L ->
                        "SEND THUMB: ${min(1000L, nowMs - track.thumbSendHoldStartAt)}/1000ms"
                    track.fistHoldStartAt > 0L && !track.fistFiredForHold ->
                        "2X FIST: ${min(500L, nowMs - track.fistHoldStartAt)}/500ms"
                    backHandTogetherPose -> "POSE: BACK-HAND COMMENTS"
                    isPhonePose -> "POSE: HAND PHONE (SEND)"
                    isClosedFistPose -> "POSE: FIST"
                    isPointerPose -> "POSE: POINTER READY"
                    else -> "SHEET: ${activeSheet.name}"
                }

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
                        fingerExtended = ext,
                        sheetState = activeSheet,
                        activeHoldLabel = holdStatus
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
        activeSheet: SheetState,
        now: Long
    ) {
        var refMotion: Sample? = null
        for (i in track.samples.size - 2 downTo 0) {
            val s = track.samples[i]
            val dt = now - s.t
            if (dt in 25L..145L) {
                refMotion = s
                if (dt >= 65L) break
            } else if (dt > 145L) {
                break
            }
        }

        var palmSpeedNorm = 0f
        if (refMotion != null) {
            val dtSec = (now - refMotion.t) / 1000f
            val dyPalmNorm = (cur.palmY - refMotion.palmY) / cur.palmLen
            palmSpeedNorm = abs(dyPalmNorm / dtSec)

            // Finger-only flexion gets slightly boosted relative gain so moving JUST the pointer finger
            // without moving the wrist triggers effortlessly!
            val dyTipAbs = (cur.pointerY - refMotion.pointerY) / cur.palmLen
            val dyTipRel = ((cur.pointerRelY - refMotion.pointerRelY) / cur.palmLen) * 1.22f
            val dyPointer = if (abs(dyTipAbs) >= abs(dyTipRel)) dyTipAbs else dyTipRel
            val vyPointer = dyPointer / dtSec

            if (abs(vyPointer) < 0.90f) {
                track.flickDownLatched = false
                track.flickUpLatched = false
            }

            val pointerValid = (cur.isPointerPose || refMotion.isPointerPose) &&
                !cur.isPhonePose && !cur.backHandTogetherPose && !cur.palmOpenFacingCam &&
                (track.palmArmedAt == 0L || now - track.palmArmedAt > 350L)

            // 1A. POINTER MOVES DOWN -> Scroll UP (SCROLL_OLD_UP)
            //     Ignored for 0.75s after any Scroll DOWN!
            if (pointerValid &&
                !track.flickDownLatched &&
                now >= track.sameDirDownCooldownUntil &&
                now >= ignoreScrollUpUntil &&
                dyPointer > 0.115f &&
                vyPointer > 1.65f
            ) {
                track.flickDownLatched = true
                track.sameDirDownCooldownUntil = now + 320L
                ignoreScrollDownUntil = now + 750L

                val label = when (activeSheet) {
                    SheetState.COMMENTS -> "POINTER DOWN · CLOSE COMMENTS"
                    SheetState.SEND -> "POINTER DOWN · PREV RECIPIENT"
                    SheetState.NONE -> "POINTER DOWN · REEL UP"
                }
                emit(label, hand, ReelsAction.SCROLL_OLD_UP, now)
                return
            }

            // 1B. POINTER MOVES UP -> Scroll DOWN (SCROLL_NEW_DOWN)
            //     Ignored for 0.75s after any Scroll UP!
            if (pointerValid &&
                !track.flickUpLatched &&
                now >= track.sameDirUpCooldownUntil &&
                now >= ignoreScrollDownUntil &&
                dyPointer < -0.115f &&
                vyPointer < -1.65f
            ) {
                track.flickUpLatched = true
                track.sameDirUpCooldownUntil = now + 320L
                ignoreScrollUpUntil = now + 750L

                val label = when (activeSheet) {
                    SheetState.COMMENTS -> "POINTER UP · COMMENTS DOWN"
                    SheetState.SEND -> "POINTER UP · NEXT RECIPIENT"
                    SheetState.NONE -> "POINTER UP · REEL DOWN"
                }
                emit(label, hand, ReelsAction.SCROLL_NEW_DOWN, now)
                return
            }
        }

        // 2. HAND PHONE GESTURE (🤙 Thumb + Pinky out, middle 3 folded) -> Open / Close Send Menu
        if (cur.isPhonePose && palmSpeedNorm < 2.8f) {
            track.lastPhoneSeenAt = now
            if (track.phonePoseStartAt == 0L) {
                track.phonePoseStartAt = now
                if (now - track.lastSheetPrewarmAt > 600L) {
                    track.lastSheetPrewarmAt = now
                    onPrewarmSheetCheck()
                }
            } else if (!track.phonePoseLatched &&
                now >= track.phoneCooldownUntil &&
                now - track.phonePoseStartAt >= 75L
            ) {
                track.phonePoseLatched = true
                track.phoneCooldownUntil = now + 750L
                val closing = (activeSheet == SheetState.SEND)
                emit(
                    if (closing) "HAND PHONE · CLOSE SEND" else "HAND PHONE · OPEN SEND",
                    hand,
                    ReelsAction.TOGGLE_SEND_LIST,
                    now
                )
                return
            }
        } else if (now - track.lastPhoneSeenAt > 140L) {
            track.phonePoseStartAt = 0L
            if (track.phonePoseLatched && now - track.lastPhoneSeenAt > 240L) {
                track.phonePoseLatched = false
            }
        }

        // 3. BACK OF HAND OPEN + ALL FINGERS EXTENDED & TOGETHER -> Open / Close Comments
        if (cur.backHandTogetherPose && palmSpeedNorm < 2.6f) {
            track.lastBackHandSeenAt = now
            track.palmArmedAt = 0L // Ensure back-of-hand never arms Palm-to-Fist!
            if (track.backHandStartAt == 0L) {
                track.backHandStartAt = now
                if (now - track.lastSheetPrewarmAt > 600L) {
                    track.lastSheetPrewarmAt = now
                    onPrewarmSheetCheck()
                }
            } else if (!track.backHandLatched &&
                now >= track.backHandCooldownUntil &&
                now - track.backHandStartAt >= 85L
            ) {
                track.backHandLatched = true
                track.backHandCooldownUntil = now + 780L
                val closing = (activeSheet == SheetState.COMMENTS)
                emit(
                    if (closing) "BACK HAND · CLOSE COMMENTS" else "BACK HAND · OPEN COMMENTS",
                    hand,
                    ReelsAction.TOGGLE_COMMENTS,
                    now
                )
                return
            }
        } else if (now - track.lastBackHandSeenAt > 140L) {
            track.backHandStartAt = 0L
            if (track.backHandLatched && now - track.lastBackHandSeenAt > 240L) {
                track.backHandLatched = false
            }
        }

        // 4. PALM TO FIST -> Save / Unsave Reel (main Reel screen)
        if (activeSheet == SheetState.NONE && cur.palmOpenFacingCam) {
            if (now - track.lastSavePrewarmAt > 900L) {
                track.lastSavePrewarmAt = now
                onPrewarmSaveCheck()
            }
            track.palmArmedAt = now
            track.armedPeakRatio = max(track.armedPeakRatio, cur.avgTipRatio)
        }
        if (activeSheet == SheetState.NONE &&
            track.palmArmedAt > 0L &&
            now - track.palmArmedAt <= 600L &&
            now >= track.saveCooldownUntil
        ) {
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
                track.saveCooldownUntil = now + 620L
                // Ignore double-speed commands for 0.5 seconds after saving any reel!
                ignoreDoubleSpeedUntil = now + 500L
                track.fistHoldStartAt = 0L
                track.fistConsumedBySave = true
                emit("PALM TO FIST · SAVE / UNSAVE", hand, ReelsAction.SAVE_AND_RETURN, now)
                return
            }
        } else if (track.palmArmedAt > 0L && now - track.palmArmedAt > 600L) {
            track.palmArmedAt = 0L
            track.armedPeakRatio = 0f
        }

        // 5. FIST HELD FOR 0.5 SECONDS -> Toggle 2x Speed (1.5s hold + slide down)
        //    Ignored for 0.5 seconds after saving any reel!
        if (cur.isClosedFistPose && palmSpeedNorm < 2.8f) {
            track.lastFistSeenAt = now
            if (activeSheet != SheetState.NONE || now < ignoreDoubleSpeedUntil || track.fistConsumedBySave) {
                track.fistHoldStartAt = 0L
            } else {
                if (track.fistHoldStartAt == 0L) {
                    track.fistHoldStartAt = now
                } else if (!track.fistFiredForHold && now - track.fistHoldStartAt >= 500L) {
                    track.fistFiredForHold = true
                    emit("0.5S FIST · 2X SPEED (1.5S)", hand, ReelsAction.TOGGLE_2X_SPEED, now)
                    return
                }
            }
        } else if (now - track.lastFistSeenAt > 160L) {
            track.fistHoldStartAt = 0L
            track.fistFiredForHold = false
            track.fistConsumedBySave = false
        }

        // 6. THUMB_UP:
        //    - On SEND MENU ONLY: Hold for 1.0 full second -> Send Reel!
        //    - Outside Send Menu (Main Reel): Instant Like (requires classifier Thumb_Up >= 0.56)!
        if (cur.isThumbUpPose && palmSpeedNorm < 2.8f) {
            track.lastThumbUpSeen = now
            if (activeSheet == SheetState.SEND) {
                if (track.thumbSendHoldStartAt == 0L) {
                    track.thumbSendHoldStartAt = now
                    track.thumbSendFired = false
                    if (now - track.lastSheetPrewarmAt > 600L) {
                        track.lastSheetPrewarmAt = now
                        onPrewarmSheetCheck()
                    }
                } else if (!track.thumbSendFired && now - track.thumbSendHoldStartAt >= 1000L) {
                    track.thumbSendFired = true
                    emit("1S THUMBS-UP · SEND REEL", hand, ReelsAction.SEND_CONFIRM, now)
                    return
                }
            } else {
                track.thumbSendHoldStartAt = 0L
                track.thumbSendFired = false
                if (activeSheet == SheetState.NONE &&
                    gestName == "Thumb_Up" &&
                    gestScore >= 0.56f &&
                    !track.thumbUpLatched &&
                    now >= track.likeCooldownUntil
                ) {
                    track.thumbUpLatched = true
                    track.likeCooldownUntil = now + 500L
                    emit("THUMB_UP · LIKE REEL", hand, ReelsAction.LIKE_REEL, now)
                    return
                }
            }
        } else if (now - track.lastThumbUpSeen > 200L) {
            track.thumbUpLatched = false
            track.thumbSendHoldStartAt = 0L
            track.thumbSendFired = false
        }

        // 7. VICTORY -> Pause / Unpause Reel (main Reel screen)
        if (activeSheet == SheetState.NONE && gestName == "Victory" && gestScore >= 0.58f && palmSpeedNorm < 2.6f) {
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
