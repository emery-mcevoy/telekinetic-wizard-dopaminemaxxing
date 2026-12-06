package com.emery.reelsgesture

import com.google.mediapipe.tasks.components.containers.Category
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

class FaceGestureEngine(
    private val getDoubleBlinkWindowMs: () -> Long,
    private val getLipBlockThreshold: () -> Float,
    private val getCurrentSheetState: () -> SheetState,
    private val onPrewarmSheetCheck: () -> Unit,
    private val onPrewarmSaveCheck: () -> Unit,
    private val onReelsAction: (ReelsAction, GestureAlert) -> Unit
) {

    companion object {
        val KEY_MESH_INDICES = intArrayOf(
            // Face oval (36 points)
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
            400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
            // Left & Right Eyes (12 points)
            33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
            // Eyebrows (10 points)
            70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
            // Nose & Mouth Center (14 points)
            168, 6, 1, 2, 61, 39, 0, 269, 291, 405, 17, 181, 13, 14
        )
    }

    private data class FaceSample(
        val t: Long,
        val yaw: Float,
        val pitch: Float,
        val gazeX: Float
    )

    private val samples = ArrayDeque<FaceSample>(48)
    private var totalCount = 0
    @Volatile var latestAlert: GestureAlert? = null

    // Rolling neutral resting baselines (calibrates automatically to user's resting face)
    private var baselineInitialized = false
    private var neutralYaw = 0f
    private var neutralPitch = 0f
    private var neutralMouthCenterDist = 0.85f
    private var neutralShrug = 0.22f
    private var neutralBrowL = 0.08f
    private var neutralBrowR = 0.08f
    private var neutralBrowInner = 0.08f
    private var neutralGeomBrowL = 0.18f
    private var neutralGeomBrowR = 0.18f
    private var neutralOpenEarL = 0.28f
    private var neutralOpenEarR = 0.28f

    // 1. Stricter Mouth-Center Upward Blink Guard
    private var blinkBlockedUntil = 0L

    // 2. High-precision fast Double-Blink vs Single-Blink state (with conservative single-blink tiebreaker)
    private var eyesCurrentlyClosed = false
    private var eyeClosedSince = 0L
    private var curClosurePeak1 = 0f
    private var curClosurePeak1At = 0L
    private var curClosureValleyMin = 1f
    private var curClosurePeak2 = 0f
    private var curClosurePeak2At = 0L
    private var curClosureMinBothEyes = 0f

    private var pendingSingleBlinkOpenAt = 0L
    private var interBlinkValleyMin = 1f
    private var secondBlinkConfirmActive = false
    private var secondBlinkStartAt = 0L
    private var secondBlinkPeak = 0f
    private var secondBlinkMinBothEyes = 0f
    private var blinkCooldownUntil = 0L

    // 3. Eye-gaze Look Left -> Look Right (Save / Unsave)
    private var lookLeftArmedAt = 0L
    private var saveCooldownUntil = 0L
    private var lastSavePrewarmAt = 0L

    // 4. 1-Eyebrow (Send List) vs 2-Eyebrow (2x Speed) classifier
    private var browEvalStartAt = 0L
    private var browPeakL = 0f
    private var browPeakR = 0f
    private var browPeakInner = 0f
    private var browLatched = false
    private var browBelowRestSince = 0L
    private var browCooldownUntil = 0L

    // 5. Smile 1.0s Hold on Send List -> Tap Send
    private var smileStartAt = 0L
    private var smileFiredForHold = false

    // 6. Nod (Like) & Head Shake (Comments)
    private var nodCooldownUntil = 0L
    private var shakeLeftPeakAt = 0L
    private var shakeRightPeakAt = 0L
    private var shakeCooldownUntil = 0L
    private var lastSheetPrewarmAt = 0L

    fun resetState() {
        samples.clear()
        baselineInitialized = false
        eyesCurrentlyClosed = false
        pendingSingleBlinkOpenAt = 0L
        secondBlinkConfirmActive = false
        lookLeftArmedAt = 0L
        browEvalStartAt = 0L
        browLatched = false
        smileStartAt = 0L
        smileFiredForHold = false
        shakeLeftPeakAt = 0L
        shakeRightPeakAt = 0L
    }

    fun process(
        result: FaceLandmarkerResult,
        nowMs: Long,
        inferenceMs: Long,
        delegateName: String,
        frameW: Int,
        frameH: Int,
        computeFullTelemetry: Boolean
    ): TelemetryFrame {
        val faces = result.faceLandmarks()
        val blendLists: List<List<Category>> = if (result.faceBlendshapes().isPresent) {
            result.faceBlendshapes().get()
        } else {
            emptyList()
        }

        val activeSheet = getCurrentSheetState()

        if (faces.isEmpty()) {
            checkPendingSingleBlinkTimeout(nowMs, false, activeSheet)
            smileStartAt = 0L
            val alert = latestAlert?.takeIf { nowMs - it.timestampMs <= 1250L }
            return TelemetryFrame(
                mode = ControlMode.FACE,
                hands = emptyList(),
                face = if (computeFullTelemetry) FaceTelemetry(
                    faceCount = 0,
                    pilotAreaPct = 0f,
                    blinkLeft = 0f,
                    blinkRight = 0f,
                    lipsUpScore = 0f,
                    blinkBlocked = nowMs < blinkBlockedUntil,
                    gazeX = 0f,
                    lookLeftArmed = false,
                    browLeftLift = 0f,
                    browRightLift = 0f,
                    smileScore = 0f,
                    smileHoldMs = 0L,
                    headYaw = 0f,
                    headPitch = 0f,
                    sheetState = activeSheet,
                    meshes = emptyList()
                ) else null,
                inferenceMs = inferenceMs,
                delegateName = delegateName,
                frameWidth = frameW,
                frameHeight = frameH,
                activeAlert = alert
            )
        }

        // Select LARGEST face in camera feed
        var pilotIdx = 0
        var maxArea = -1f
        val areas = FloatArray(faces.size)

        for (i in faces.indices) {
            val lms = faces[i]
            if (lms.size < 468) continue
            var minX = 1f; var maxX = 0f; var minY = 1f; var maxY = 0f
            for (k in KEY_MESH_INDICES) {
                if (k < lms.size) {
                    val p = lms[k]
                    minX = min(minX, p.x()); maxX = max(maxX, p.x())
                    minY = min(minY, p.y()); maxY = max(maxY, p.y())
                }
            }
            val area = max(0f, maxX - minX) * max(0f, maxY - minY)
            areas[i] = area
            if (area > maxArea) {
                maxArea = area
                pilotIdx = i
            }
        }

        val lms = faces[pilotIdx]
        if (lms.size < 468) {
            return TelemetryFrame(
                mode = ControlMode.FACE,
                hands = emptyList(),
                face = null,
                inferenceMs = inferenceMs,
                delegateName = delegateName,
                frameWidth = frameW,
                frameHeight = frameH,
                activeAlert = latestAlert?.takeIf { nowMs - it.timestampMs <= 1250L }
            )
        }

        val blends = blendLists.getOrNull(pilotIdx) ?: emptyList()
        val blendMap = HashMap<String, Float>(blends.size * 2)
        for (c in blends) {
            blendMap[c.categoryName()] = c.score()
        }
        fun b(name: String): Float = blendMap[name] ?: 0f

        // --- 1. Skull Yaw & Pitch ---
        val leftCheek = lms[234]
        val rightCheek = lms[454]
        val noseTip = lms[1]
        val glabella = lms[168]
        val noseBase = lms[2]

        val cheekSpan = max(0.05f, hypot(rightCheek.x() - leftCheek.x(), rightCheek.y() - leftCheek.y()))
        val midCheekX = (leftCheek.x() + rightCheek.x()) * 0.5f
        val midCheekY = (leftCheek.y() + rightCheek.y()) * 0.5f

        val rawYaw = (midCheekX - noseTip.x()) / cheekSpan
        val rawPitch = (noseTip.y() - midCheekY) / cheekSpan
        val noseBridgeLen = max(0.025f, hypot(noseBase.x() - glabella.x(), noseBase.y() - glabella.y()))

        // --- 2. Smile & Stricter Mouth-Center Upward Blink Guard ---
        val smileScore = (b("mouthSmileLeft") + b("mouthSmileRight")) * 0.5f
        val jawOpen = b("jawOpen")
        val pucker = b("mouthPucker")

        // Center of mouth vertical distance from upper nose bridge (168):
        // Uses central lip landmarks (0 upper philtrum, 13 upper inner, 14 lower inner, 17 lower lip center)
        val mouthCenterX = (lms[0].x() + lms[13].x() + lms[14].x() + lms[17].x()) * 0.25f
        val mouthCenterY = (lms[0].y() + lms[13].y() + lms[14].y() + lms[17].y()) * 0.25f
        val curMouthCenterDist = hypot(mouthCenterX - glabella.x(), mouthCenterY - glabella.y()) / noseBridgeLen
        val rawShrug = b("mouthShrugLower") * 0.65f + b("mouthShrugUpper") * 0.35f

        // --- 3. Zero-lag Geometric EAR + Blendshape Blink Signal ---
        // Anatomical right eye (33..133, 159/145) & left eye (362..263, 386/374)
        val rEyeW = max(0.008f, hypot(lms[133].x() - lms[33].x(), lms[133].y() - lms[33].y()))
        val rEyeH = (hypot(lms[159].x() - lms[145].x(), lms[159].y() - lms[145].y()) +
            hypot(lms[158].x() - lms[153].x(), lms[158].y() - lms[153].y())) * 0.5f
        val curEarR = rEyeH / rEyeW

        val lEyeW = max(0.008f, hypot(lms[263].x() - lms[362].x(), lms[263].y() - lms[362].y()))
        val lEyeH = (hypot(lms[386].x() - lms[374].x(), lms[386].y() - lms[374].y()) +
            hypot(lms[385].x() - lms[380].x(), lms[385].y() - lms[380].y())) * 0.5f
        val curEarL = lEyeH / lEyeW

        val blinkL = b("eyeBlinkLeft")
        val blinkR = b("eyeBlinkRight")
        val blendAvgBlink = (blinkL + blinkR) * 0.5f

        // --- 4. Left vs Right Eyebrow Lift (Blendshape + Geometric Brow-to-Eye Height) ---
        val rEyeCenterY = (lms[33].y() + lms[133].y()) * 0.5f
        val lEyeCenterY = (lms[362].y() + lms[263].y()) * 0.5f
        val rBrowY = (lms[105].y() + lms[66].y()) * 0.5f
        val lBrowY = (lms[334].y() + lms[296].y()) * 0.5f
        val curGeomBrowR = (rEyeCenterY - rBrowY) / cheekSpan // subject's right brow
        val curGeomBrowL = (lEyeCenterY - lBrowY) / cheekSpan // subject's left brow

        val rawBrowOuterL = b("browOuterUpLeft")
        val rawBrowOuterR = b("browOuterUpRight")
        val rawBrowInner = b("browInnerUp")

        if (!baselineInitialized) {
            neutralYaw = rawYaw
            neutralPitch = rawPitch
            neutralMouthCenterDist = curMouthCenterDist
            neutralShrug = min(0.38f, rawShrug)
            neutralBrowL = min(0.20f, rawBrowOuterL)
            neutralBrowR = min(0.20f, rawBrowOuterR)
            neutralBrowInner = min(0.20f, rawBrowInner)
            neutralGeomBrowL = curGeomBrowL
            neutralGeomBrowR = curGeomBrowR
            if (blendAvgBlink < 0.20f) {
                neutralOpenEarL = curEarL.coerceIn(0.18f, 0.42f)
                neutralOpenEarR = curEarR.coerceIn(0.18f, 0.42f)
            }
            baselineInitialized = true
        }

        if (samples.isNotEmpty() && nowMs - samples.last().t > 450L) {
            samples.clear()
        }

        val prevSample = samples.lastOrNull { nowMs - it.t in 30L..140L }
        val dtPrevSec = if (prevSample != null) (nowMs - prevSample.t) / 1000f else 0.033f
        val yawVel = if (prevSample != null) (rawYaw - prevSample.yaw) / dtPrevSec else 0f
        val pitchVel = if (prevSample != null) (rawPitch - prevSample.pitch) / dtPrevSec else 0f

        // Compute Mouth-Center Upward Lift relative to resting neutral face:
        // Requires BOTH upward geometric displacement of the center of the mouth AND shrug activation!
        val mouthUpDelta = neutralMouthCenterDist - curMouthCenterDist
        val geomMouthUpScore = max(0f, mouthUpDelta * 3.1f)
        val shrugDeltaScore = max(0f, (rawShrug - neutralShrug) * 1.45f)

        val lipsUpScore = if (jawOpen > 0.18f || smileScore > 0.36f || pucker > 0.72f || geomMouthUpScore < 0.13f) {
            0f
        } else {
            (geomMouthUpScore * 0.62f + shrugDeltaScore * 0.38f).coerceIn(0f, 1f)
        }

        val lipThresh = getLipBlockThreshold()
        if (lipsUpScore >= lipThresh) {
            blinkBlockedUntil = nowMs + 130L
        }
        val blinkBlocked = nowMs < blinkBlockedUntil
        if (blinkBlocked) {
            pendingSingleBlinkOpenAt = 0L
            secondBlinkConfirmActive = false
            eyesCurrentlyClosed = false
        }

        // Adapt resting baselines smoothly when face is calm & neutral
        if (abs(yawVel) < 0.22f && abs(pitchVel) < 0.22f) {
            neutralYaw = neutralYaw * 0.96f + rawYaw * 0.04f
            neutralPitch = neutralPitch * 0.96f + rawPitch * 0.04f

            if (jawOpen < 0.12f && smileScore < 0.22f && lipsUpScore < lipThresh * 0.55f) {
                neutralMouthCenterDist = neutralMouthCenterDist * 0.97f + curMouthCenterDist * 0.03f
                neutralShrug = neutralShrug * 0.97f + rawShrug * 0.03f
            }
            if (!browLatched && browEvalStartAt == 0L && rawBrowOuterL < 0.28f && rawBrowOuterR < 0.28f && rawBrowInner < 0.28f) {
                neutralBrowL = neutralBrowL * 0.97f + rawBrowOuterL * 0.03f
                neutralBrowR = neutralBrowR * 0.97f + rawBrowOuterR * 0.03f
                neutralBrowInner = neutralBrowInner * 0.97f + rawBrowInner * 0.03f
                neutralGeomBrowL = neutralGeomBrowL * 0.97f + curGeomBrowL * 0.03f
                neutralGeomBrowR = neutralGeomBrowR * 0.97f + curGeomBrowR * 0.03f
            }
            if (blendAvgBlink < 0.14f) {
                neutralOpenEarL = neutralOpenEarL * 0.97f + curEarL.coerceIn(0.16f, 0.44f) * 0.03f
                neutralOpenEarR = neutralOpenEarR * 0.97f + curEarR.coerceIn(0.16f, 0.44f) * 0.03f
            }
        }

        // Per-brow lift signals (combining blendshape delta + geometric brow-to-eye lift)
        val geomLiftL = max(0f, (curGeomBrowL - neutralGeomBrowL) * 6.0f)
        val geomLiftR = max(0f, (curGeomBrowR - neutralGeomBrowR) * 6.0f)
        val liftL = max(max(0f, rawBrowOuterL - neutralBrowL), geomLiftL)
        val liftR = max(max(0f, rawBrowOuterR - neutralBrowR), geomLiftR)
        val liftInner = max(0f, rawBrowInner - neutralBrowInner)

        // Fast zero-lag blink signal combining blendshapes and geometric EAR
        val geomCloseL = ((neutralOpenEarL - curEarL) / max(0.08f, neutralOpenEarL * 0.62f)).coerceIn(0f, 1f)
        val geomCloseR = ((neutralOpenEarR - curEarR) / max(0.08f, neutralOpenEarR * 0.62f)).coerceIn(0f, 1f)
        val geomCloseAvg = (geomCloseL + geomCloseR) * 0.5f

        // Use geometric EAR openness to catch rapid mid-double-blink reopenings without lag!
        val fastBlinkSig = if (geomCloseAvg < blendAvgBlink - 0.12f) {
            (blendAvgBlink * 0.40f + geomCloseAvg * 0.60f)
        } else {
            max(blendAvgBlink, geomCloseAvg * 0.88f)
        }
        val minBothEyes = min(max(blinkL, geomCloseL * 0.85f), max(blinkR, geomCloseR * 0.85f))

        // Horizontal Eye Gaze
        val lookUserLeft = (b("eyeLookOutLeft") + b("eyeLookInRight")) * 0.5f
        val lookUserRight = (b("eyeLookOutRight") + b("eyeLookInLeft")) * 0.5f
        var gazeX = lookUserRight - lookUserLeft
        if (lms.size >= 478) {
            val rEyeOuter = lms[33]; val rEyeInner = lms[133]; val rIris = lms[468]
            val lEyeInner = lms[362]; val lEyeOuter = lms[263]; val lIris = lms[473]
            val rWidth = max(0.008f, abs(rEyeInner.x() - rEyeOuter.x()))
            val lWidth = max(0.008f, abs(lEyeOuter.x() - lEyeInner.x()))
            val rCenter = (rEyeOuter.x() + rEyeInner.x()) * 0.5f
            val lCenter = (lEyeInner.x() + lEyeOuter.x()) * 0.5f
            val irisOffsetRight = (((rCenter - rIris.x()) / rWidth) + ((lCenter - lIris.x()) / lWidth)) * 0.9f
            gazeX = gazeX * 0.72f + irisOffsetRight * 0.28f
        }

        val relYaw = rawYaw - neutralYaw
        val relPitch = rawPitch - neutralPitch

        val curSample = FaceSample(
            t = nowMs,
            yaw = rawYaw,
            pitch = rawPitch,
            gazeX = gazeX
        )
        samples.addLast(curSample)
        while (samples.size > 45 || (samples.isNotEmpty() && nowMs - samples.first().t > 950L)) {
            samples.removeFirst()
        }

        evaluateFacialGestures(
            now = nowMs,
            activeSheet = activeSheet,
            fastBlinkSig = fastBlinkSig,
            minBothEyes = minBothEyes,
            blinkBlocked = blinkBlocked,
            gazeX = gazeX,
            liftL = liftL,
            liftR = liftR,
            liftInner = liftInner,
            smileScore = smileScore,
            relYaw = relYaw,
            relPitch = relPitch,
            yawVel = yawVel,
            pitchVel = pitchVel
        )

        val smileHoldDuration = if (activeSheet == SheetState.SEND && smileStartAt > 0L) {
            nowMs - smileStartAt
        } else 0L

        val faceTelem = if (computeFullTelemetry) {
            val meshSummaries = ArrayList<FaceMeshSummary>(faces.size)
            for (i in faces.indices) {
                val fl = faces[i]
                val pts = ArrayList<Vec3>(KEY_MESH_INDICES.size)
                for (idx in KEY_MESH_INDICES) {
                    if (idx < fl.size) {
                        val p = fl[idx]
                        pts.add(Vec3(p.x(), p.y(), p.z()))
                    }
                }
                meshSummaries.add(
                    FaceMeshSummary(
                        isPilot = (i == pilotIdx),
                        bboxArea = areas[i],
                        keyPoints = pts
                    )
                )
            }
            FaceTelemetry(
                faceCount = faces.size,
                pilotAreaPct = maxArea * 100f,
                blinkLeft = blinkL,
                blinkRight = blinkR,
                lipsUpScore = lipsUpScore,
                blinkBlocked = blinkBlocked,
                gazeX = gazeX,
                lookLeftArmed = (lookLeftArmedAt > 0L && nowMs - lookLeftArmedAt <= 850L),
                browLeftLift = liftL,
                browRightLift = liftR,
                smileScore = smileScore,
                smileHoldMs = smileHoldDuration,
                headYaw = relYaw,
                headPitch = relPitch,
                sheetState = activeSheet,
                meshes = meshSummaries
            )
        } else null

        val alert = latestAlert?.takeIf { nowMs - it.timestampMs <= 1250L }
        return TelemetryFrame(
            mode = ControlMode.FACE,
            hands = emptyList(),
            face = faceTelem,
            inferenceMs = inferenceMs,
            delegateName = delegateName,
            frameWidth = frameW,
            frameHeight = frameH,
            activeAlert = alert
        )
    }

    private fun fireSingleBlinkForContext(now: Long, sheet: SheetState) {
        blinkCooldownUntil = now + 200L
        when (sheet) {
            SheetState.SEND -> {
                emit("BLINK · NEXT RECIPIENT", "FACE", ReelsAction.SEND_SELECT_NEXT, now)
            }
            SheetState.COMMENTS -> {
                emit("BLINK · COMMENTS DOWN 25%", "FACE", ReelsAction.BLINK_SCROLL_DOWN, now)
            }
            SheetState.NONE -> {
                emit("BLINK · NEW REEL (DOWN)", "FACE", ReelsAction.BLINK_SCROLL_DOWN, now)
            }
        }
    }

    private fun fireDoubleBlinkForContext(now: Long, sheet: SheetState) {
        blinkCooldownUntil = now + 360L
        when (sheet) {
            SheetState.SEND -> {
                // On Send List only, blinking advances recipient selection cleanly
                emit("BLINK · NEXT RECIPIENT", "FACE", ReelsAction.SEND_SELECT_NEXT, now)
            }
            SheetState.COMMENTS -> {
                emit("2X BLINK · COMMENTS UP 25%", "FACE", ReelsAction.BLINK_SCROLL_UP, now)
            }
            SheetState.NONE -> {
                emit("2X BLINK · OLD REEL (UP)", "FACE", ReelsAction.BLINK_SCROLL_UP, now)
            }
        }
    }

    private fun checkPendingSingleBlinkTimeout(now: Long, blinkBlocked: Boolean, sheet: SheetState): Boolean {
        if (pendingSingleBlinkOpenAt <= 0L || secondBlinkConfirmActive) return false
        if (blinkBlocked) {
            pendingSingleBlinkOpenAt = 0L
            return false
        }
        // On the Send List, single blink doesn't need to wait for double-blink disambiguation!
        val waitMs = if (sheet == SheetState.SEND) 40L else getDoubleBlinkWindowMs()
        if (now - pendingSingleBlinkOpenAt >= waitMs) {
            pendingSingleBlinkOpenAt = 0L
            fireSingleBlinkForContext(now, sheet)
            return true
        }
        return false
    }

    private fun evaluateFacialGestures(
        now: Long,
        activeSheet: SheetState,
        fastBlinkSig: Float,
        minBothEyes: Float,
        blinkBlocked: Boolean,
        gazeX: Float,
        liftL: Float,
        liftR: Float,
        liftInner: Float,
        smileScore: Float,
        relYaw: Float,
        relPitch: Float,
        yawVel: Float,
        pitchVel: Float
    ) {
        val headMovingFast = abs(yawVel) > 0.55f || abs(pitchVel) > 0.55f

        // 0. SMILE FOR 1 FULL SECOND ON SEND LIST ONLY -> Hit Send Button Once
        if (activeSheet == SheetState.SEND) {
            if (smileScore >= 0.50f) {
                if (smileStartAt == 0L) {
                    smileStartAt = now
                } else if (!smileFiredForHold && now - smileStartAt >= 1000L) {
                    smileFiredForHold = true
                    emit("1S SMILE · SEND REEL", "FACE", ReelsAction.SEND_CONFIRM_SMILE, now)
                    return
                }
            } else if (smileScore < 0.32f) {
                smileStartAt = 0L
                smileFiredForHold = false
            }
        } else {
            // Smiling when Send List is NOT active does nothing
            smileStartAt = 0L
            smileFiredForHold = false
        }

        // A. SHAKE HEAD (Left AND Right) -> Open / Close Comments
        if (abs(relYaw) > 0.085f && now - lastSheetPrewarmAt > 650L) {
            lastSheetPrewarmAt = now
            onPrewarmSheetCheck()
        }
        if (abs(relPitch) < 0.11f && now >= shakeCooldownUntil) {
            if (relYaw < -0.115f && yawVel < -0.25f) {
                shakeLeftPeakAt = now
            }
            if (relYaw > 0.115f && yawVel > 0.25f) {
                shakeRightPeakAt = now
            }
            if (shakeLeftPeakAt > 0L && shakeRightPeakAt > 0L) {
                val gap = abs(shakeLeftPeakAt - shakeRightPeakAt)
                if (gap in 55L..760L && now - max(shakeLeftPeakAt, shakeRightPeakAt) <= 120L) {
                    shakeLeftPeakAt = 0L
                    shakeRightPeakAt = 0L
                    lookLeftArmedAt = 0L
                    pendingSingleBlinkOpenAt = 0L
                    secondBlinkConfirmActive = false
                    shakeCooldownUntil = now + 800L
                    val closing = (activeSheet == SheetState.COMMENTS)
                    emit(
                        if (closing) "HEAD SHAKE · LEAVE COMMENTS" else "HEAD SHAKE · OPEN COMMENTS",
                        "FACE",
                        ReelsAction.TOGGLE_COMMENTS,
                        now
                    )
                    return
                }
            }
        }
        if (shakeLeftPeakAt > 0L && now - shakeLeftPeakAt > 780L) shakeLeftPeakAt = 0L
        if (shakeRightPeakAt > 0L && now - shakeRightPeakAt > 780L) shakeRightPeakAt = 0L

        // B. NOD (Up or Down) -> Press Like Button (only when not in Send/Comments sheet)
        if (activeSheet == SheetState.NONE && now >= nodCooldownUntil && abs(relYaw) < 0.11f && abs(yawVel) < 0.45f) {
            val refPitchSample = samples.firstOrNull { now - it.t in 45L..175L }
            if (refPitchSample != null) {
                val dt = (now - refPitchSample.t) / 1000f
                val dPitch = samples.last().pitch - refPitchSample.pitch
                val vPitch = dPitch / dt
                val dYaw = abs(samples.last().yaw - refPitchSample.yaw)

                if (abs(dPitch) > 0.082f && abs(vPitch) > 0.72f && dYaw < abs(dPitch) * 0.70f) {
                    nodCooldownUntil = now + 680L
                    pendingSingleBlinkOpenAt = 0L
                    secondBlinkConfirmActive = false
                    val dir = if (dPitch > 0f) "DOWN" else "UP"
                    emit("NOD $dir · LIKE REEL", "FACE", ReelsAction.LIKE_REEL, now)
                    return
                }
            }
        }

        // C. LOOK LEFT, THEN LOOK RIGHT -> Save & Return / Unsave (when not in Send/Comments sheet)
        val headSteadyForGaze = abs(relYaw) < 0.105f && abs(yawVel) < 0.40f && abs(pitchVel) < 0.42f
        if (activeSheet == SheetState.NONE && headSteadyForGaze && fastBlinkSig < 0.38f && now >= saveCooldownUntil) {
            if (gazeX < -0.31f) {
                lookLeftArmedAt = now
                if (now - lastSavePrewarmAt > 850L) {
                    lastSavePrewarmAt = now
                    onPrewarmSaveCheck()
                }
            } else if (lookLeftArmedAt > 0L && now - lookLeftArmedAt in 60L..850L && gazeX > 0.31f) {
                lookLeftArmedAt = 0L
                saveCooldownUntil = now + 850L
                emit("LOOK L->R · SAVE / UNSAVE", "FACE", ReelsAction.SAVE_AND_RETURN, now)
                return
            }
        }
        if (lookLeftArmedAt > 0L && now - lookLeftArmedAt > 850L) {
            lookLeftArmedAt = 0L
        }

        // D. EYEBROW CLASSIFIER:
        //    - BOTH Eyebrows Raised -> Toggle 2x Speed (0.6s hold + slide down)
        //    - ONE Eyebrow Raised ONLY -> Open / Close Send List
        val maxSideLift = max(liftL, liftR)
        val minSideLift = min(liftL, liftR)

        if (!headMovingFast && fastBlinkSig < 0.38f) {
            if (!browLatched && now >= browCooldownUntil && (maxSideLift >= 0.25f || liftInner >= 0.32f)) {
                if (browEvalStartAt == 0L) {
                    browEvalStartAt = now
                    browPeakL = liftL
                    browPeakR = liftR
                    browPeakInner = liftInner
                    if (now - lastSheetPrewarmAt > 650L) {
                        lastSheetPrewarmAt = now
                        onPrewarmSheetCheck()
                    }
                } else {
                    browPeakL = max(browPeakL, liftL)
                    browPeakR = max(browPeakR, liftR)
                    browPeakInner = max(browPeakInner, liftInner)

                    if (now - browEvalStartAt >= 95L) {
                        val pMax = max(browPeakL, browPeakR)
                        val pMin = min(browPeakL, browPeakR)
                        val pDiff = abs(browPeakL - browPeakR)

                        val isBothBrows = (pMin >= 0.24f && pDiff < 0.22f) ||
                            (browPeakInner >= 0.38f && pMin >= 0.18f && pDiff < 0.20f)
                        val isSingleBrow = !isBothBrows &&
                            pMax >= 0.27f &&
                            pMin <= 0.16f &&
                            pDiff >= 0.16f

                        browEvalStartAt = 0L
                        if (isSingleBrow) {
                            browLatched = true
                            browBelowRestSince = 0L
                            browCooldownUntil = now + 780L
                            val closingSend = (activeSheet == SheetState.SEND)
                            emit(
                                if (closingSend) "1 EYEBROW · CLOSE SEND LIST" else "1 EYEBROW · OPEN SEND LIST",
                                "FACE",
                                ReelsAction.TOGGLE_SEND_LIST,
                                now
                            )
                            return
                        } else if (isBothBrows && activeSheet == SheetState.NONE) {
                            browLatched = true
                            browBelowRestSince = 0L
                            browCooldownUntil = now + 980L
                            emit("2 EYEBROWS · 2X SPEED (0.6S)", "FACE", ReelsAction.TOGGLE_2X_SPEED, now)
                            return
                        }
                    }
                }
            } else if (browEvalStartAt > 0L && maxSideLift < 0.18f && liftInner < 0.22f) {
                browEvalStartAt = 0L
            }

            if (browLatched) {
                if (maxSideLift < 0.15f && liftInner < 0.18f) {
                    if (browBelowRestSince == 0L) browBelowRestSince = now
                    else if (now - browBelowRestSince >= 170L) {
                        browLatched = false
                        browBelowRestSince = 0L
                    }
                } else {
                    browBelowRestSince = 0L
                }
            }
        }

        // E. BLINK & FAST DOUBLE-BLINK DETECTOR (with conservative Single-Blink Tiebreaker)
        if (!blinkBlocked && !headMovingFast && now >= blinkCooldownUntil) {
            val closeThresh = 0.45f
            val openThresh = 0.34f
            val dblWindow = getDoubleBlinkWindowMs()

            // Track open-eye valley between Blink #1 and potential Blink #2
            if (pendingSingleBlinkOpenAt > 0L && !eyesCurrentlyClosed) {
                interBlinkValleyMin = min(interBlinkValleyMin, fastBlinkSig)
            }

            // Confirming a second blink peak so noisy twitches tie-break to single blink
            if (secondBlinkConfirmActive) {
                secondBlinkPeak = max(secondBlinkPeak, fastBlinkSig)
                secondBlinkMinBothEyes = max(secondBlinkMinBothEyes, minBothEyes)

                val clearSecondBlink = secondBlinkPeak >= 0.56f &&
                    secondBlinkMinBothEyes >= 0.38f &&
                    interBlinkValleyMin <= 0.30f &&
                    (secondBlinkPeak - interBlinkValleyMin) >= 0.24f

                if (clearSecondBlink) {
                    secondBlinkConfirmActive = false
                    pendingSingleBlinkOpenAt = 0L
                    eyesCurrentlyClosed = true
                    eyeClosedSince = -1L // consumed
                    fireDoubleBlinkForContext(now, activeSheet)
                    return
                } else if (fastBlinkSig < openThresh || now - secondBlinkStartAt > 160L) {
                    // TIEBREAKER: Serious doubt whether Blink #2 was real -> treat as SINGLE blink!
                    secondBlinkConfirmActive = false
                    pendingSingleBlinkOpenAt = 0L
                    eyesCurrentlyClosed = false
                    eyeClosedSince = 0L
                    fireSingleBlinkForContext(now, activeSheet)
                    return
                }
            } else if (!eyesCurrentlyClosed) {
                if (fastBlinkSig >= closeThresh && minBothEyes >= 0.35f && maxSideLift < 0.48f) {
                    if (pendingSingleBlinkOpenAt > 0L && now - pendingSingleBlinkOpenAt in 15L..(dblWindow + 40L)) {
                        // Candidate Blink #2 started! Enter short confirmation check
                        secondBlinkConfirmActive = true
                        secondBlinkStartAt = now
                        secondBlinkPeak = fastBlinkSig
                        secondBlinkMinBothEyes = minBothEyes
                        if (fastBlinkSig >= 0.58f && minBothEyes >= 0.39f && interBlinkValleyMin <= 0.28f) {
                            secondBlinkConfirmActive = false
                            pendingSingleBlinkOpenAt = 0L
                            eyesCurrentlyClosed = true
                            eyeClosedSince = -1L
                            fireDoubleBlinkForContext(now, activeSheet)
                            return
                        }
                    } else {
                        eyesCurrentlyClosed = true
                        eyeClosedSince = now
                        curClosurePeak1 = fastBlinkSig
                        curClosurePeak1At = now
                        curClosureValleyMin = 1f
                        curClosurePeak2 = 0f
                        curClosurePeak2At = 0L
                        curClosureMinBothEyes = minBothEyes
                    }
                }
            } else {
                // Eyes currently in a closure episode: track M-curve valley for ultra-fast double blinks!
                if (eyeClosedSince > 0L) {
                    curClosureMinBothEyes = max(curClosureMinBothEyes, minBothEyes)
                    if (curClosureValleyMin == 1f) {
                        if (fastBlinkSig >= curClosurePeak1) {
                            curClosurePeak1 = fastBlinkSig
                            curClosurePeak1At = now
                        } else if (curClosurePeak1 >= 0.56f && fastBlinkSig <= curClosurePeak1 - 0.16f) {
                            curClosureValleyMin = fastBlinkSig
                        }
                    } else {
                        if (fastBlinkSig < curClosureValleyMin && curClosurePeak2 == 0f) {
                            curClosureValleyMin = fastBlinkSig
                        } else if (fastBlinkSig > curClosureValleyMin + 0.16f) {
                            if (fastBlinkSig > curClosurePeak2) {
                                curClosurePeak2 = fastBlinkSig
                                curClosurePeak2At = now
                            }
                        }
                    }

                    // Check if an unmistakable fast M-curve double-blink just completed its second peak!
                    val unambiguousFastDouble = curClosurePeak1 >= 0.58f &&
                        curClosureValleyMin <= 0.42f &&
                        (curClosurePeak1 - curClosureValleyMin) >= 0.24f &&
                        curClosurePeak2 >= 0.58f &&
                        (curClosurePeak2 - curClosureValleyMin) >= 0.24f &&
                        curClosureMinBothEyes >= 0.38f &&
                        (curClosurePeak2At - curClosurePeak1At) in 65L..360L

                    if (unambiguousFastDouble) {
                        eyeClosedSince = -1L // mark consumed
                        pendingSingleBlinkOpenAt = 0L
                        fireDoubleBlinkForContext(now, activeSheet)
                        return
                    }
                }

                // Reopened!
                if (fastBlinkSig <= openThresh) {
                    val closedDur = if (eyeClosedSince > 0L) now - eyeClosedSince else -1L
                    val hadValidSingle = closedDur in 35L..450L && curClosurePeak1 >= 0.48f && curClosureMinBothEyes >= 0.36f
                    eyesCurrentlyClosed = false
                    eyeClosedSince = 0L

                    // Note: If there was a noisy/doubtful partial dip inside a single closure that failed
                    // `unambiguousFastDouble`, our tiebreaker automatically treats it here as a SINGLE blink!
                    if (hadValidSingle) {
                        if (activeSheet == SheetState.SEND) {
                            fireSingleBlinkForContext(now, activeSheet)
                            return
                        } else {
                            pendingSingleBlinkOpenAt = now
                            interBlinkValleyMin = fastBlinkSig
                        }
                    }
                }
            }
        }

        checkPendingSingleBlinkTimeout(now, blinkBlocked, activeSheet)
    }

    private fun emit(label: String, source: String, action: ReelsAction, now: Long) {
        totalCount += 1
        val alert = GestureAlert(label, source, action, totalCount, now)
        latestAlert = alert
        onReelsAction(action, alert)
    }
}
