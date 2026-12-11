package com.emery.reelsgesture

import com.google.mediapipe.tasks.components.containers.Category
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

class FaceGestureEngine(
    private val getLongBlinkMs: () -> Long,
    private val getBlinkDeltaThreshold: () -> Float,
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

    // Rolling neutral resting baselines
    private var baselineInitialized = false
    private var neutralYaw = 0f
    private var neutralPitch = 0f
    private var neutralNoseLipRatio = 0.24f
    private var neutralShrugLower = 0.16f
    private var neutralShrugUpper = 0.12f
    private var neutralBrowL = 0.08f
    private var neutralBrowR = 0.08f
    private var neutralBrowInner = 0.08f
    private var neutralGeomBrowL = 0.18f
    private var neutralGeomBrowR = 0.18f
    private var neutralOpenEarL = 0.28f
    private var neutralOpenEarR = 0.28f
    private var restingBlinkBaseline = 0.05f
    private var prevSensBlink = 0.05f

    // 1. Balanced Mouth-Up Blink Guard
    private var blinkBlockedUntil = 0L

    // 2. Ultra-Sensitive Blink + 0.5s Long-Blink State Machine (zero post-blink delay!)
    private var eyesClosedNow = false
    private var closedStartedAt = 0L
    private var closurePeakScore = 0f
    private var actionFiredThisClosure = false
    private var blinkCooldownUntil = 0L

    // 3. Eye-gaze Look Left -> Look Right (Save / Unsave)
    private var lookLeftArmedAt = 0L
    private var saveCooldownUntil = 0L
    private var lastSavePrewarmAt = 0L

    // 4. 1-Eyebrow (relaxed) vs 2-Eyebrow (2x speed) classifier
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
        eyesClosedNow = false
        closedStartedAt = 0L
        closurePeakScore = 0f
        actionFiredThisClosure = false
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
            eyesClosedNow = false
            closedStartedAt = 0L
            actionFiredThisClosure = false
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
                    longBlinkHeldMs = 0L,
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
        val upperLipTop = lms[0]

        val cheekSpan = max(0.05f, hypot(rightCheek.x() - leftCheek.x(), rightCheek.y() - leftCheek.y()))
        val midCheekX = (leftCheek.x() + rightCheek.x()) * 0.5f
        val midCheekY = (leftCheek.y() + rightCheek.y()) * 0.5f

        val rawYaw = (midCheekX - noseTip.x()) / cheekSpan
        val rawPitch = (noseTip.y() - midCheekY) / cheekSpan
        val noseBridgeLen = max(0.025f, hypot(noseBase.x() - glabella.x(), noseBase.y() - glabella.y()))

        val mouthCenterTopX = (upperLipTop.x() + lms[13].x()) * 0.5f
        val mouthCenterTopY = (upperLipTop.y() + lms[13].y()) * 0.5f
        val curNoseLipRatio = hypot(mouthCenterTopX - noseBase.x(), mouthCenterTopY - noseBase.y()) / noseBridgeLen

        // --- 2. Blendshapes + High-Gain Geometric EAR for VERY Sensitive Blink Detection ---
        val smileScore = (b("mouthSmileLeft") + b("mouthSmileRight")) * 0.5f
        val jawOpen = b("jawOpen")
        val pucker = b("mouthPucker")
        val shrugLower = b("mouthShrugLower")
        val shrugUpper = b("mouthShrugUpper")

        // 3-pair vertical eyelid aperture per eye for ultra-clean EAR sensitivity
        val rEyeW = max(0.008f, hypot(lms[133].x() - lms[33].x(), lms[133].y() - lms[33].y()))
        val rEyeH = (
            hypot(lms[159].x() - lms[145].x(), lms[159].y() - lms[145].y()) +
            hypot(lms[158].x() - lms[153].x(), lms[158].y() - lms[153].y()) +
            hypot(lms[160].x() - lms[144].x(), lms[160].y() - lms[144].y())
        ) / 3f
        val curEarR = rEyeH / rEyeW

        val lEyeW = max(0.008f, hypot(lms[263].x() - lms[362].x(), lms[263].y() - lms[362].y()))
        val lEyeH = (
            hypot(lms[386].x() - lms[374].x(), lms[386].y() - lms[374].y()) +
            hypot(lms[385].x() - lms[380].x(), lms[385].y() - lms[380].y()) +
            hypot(lms[387].x() - lms[373].x(), lms[387].y() - lms[373].y())
        ) / 3f
        val curEarL = lEyeH / lEyeW

        val rawBlinkL = b("eyeBlinkLeft")
        val rawBlinkR = b("eyeBlinkRight")

        // Eyebrows
        val rEyeCenterY = (lms[33].y() + lms[133].y()) * 0.5f
        val lEyeCenterY = (lms[362].y() + lms[263].y()) * 0.5f
        val rBrowY = (lms[105].y() + lms[66].y()) * 0.5f
        val lBrowY = (lms[334].y() + lms[296].y()) * 0.5f
        val curGeomBrowR = (rEyeCenterY - rBrowY) / cheekSpan
        val curGeomBrowL = (lEyeCenterY - lBrowY) / cheekSpan

        val rawBrowOuterL = b("browOuterUpLeft")
        val rawBrowOuterR = b("browOuterUpRight")
        val rawBrowInner = b("browInnerUp")

        if (!baselineInitialized) {
            neutralYaw = rawYaw
            neutralPitch = rawPitch
            neutralNoseLipRatio = curNoseLipRatio
            neutralShrugLower = min(0.32f, shrugLower)
            neutralShrugUpper = min(0.28f, shrugUpper)
            neutralBrowL = min(0.20f, rawBrowOuterL)
            neutralBrowR = min(0.20f, rawBrowOuterR)
            neutralBrowInner = min(0.20f, rawBrowInner)
            neutralGeomBrowL = curGeomBrowL
            neutralGeomBrowR = curGeomBrowR
            neutralOpenEarL = curEarL.coerceIn(0.14f, 0.45f)
            neutralOpenEarR = curEarR.coerceIn(0.14f, 0.45f)
            restingBlinkBaseline = min(0.18f, (rawBlinkL + rawBlinkR) * 0.5f)
            prevSensBlink = restingBlinkBaseline
            baselineInitialized = true
        }

        if (samples.isNotEmpty() && nowMs - samples.last().t > 450L) {
            samples.clear()
        }

        val prevSample = samples.lastOrNull { nowMs - it.t in 30L..140L }
        val dtPrevSec = if (prevSample != null) (nowMs - prevSample.t) / 1000f else 0.033f
        val yawVel = if (prevSample != null) (rawYaw - prevSample.yaw) / dtPrevSec else 0f
        val pitchVel = if (prevSample != null) (rawPitch - prevSample.pitch) / dtPrevSec else 0f

        // Balanced mouth-up blink guard (default 34%)
        val geomLipLift = max(0f, (neutralNoseLipRatio - curNoseLipRatio) * 3.6f)
        val shrugLift = max(
            max(0f, shrugLower - neutralShrugLower) * 1.25f,
            max(0f, shrugUpper - neutralShrugUpper) * 1.10f
        )
        val hasIntentionalUpwardMove = geomLipLift >= 0.045f || shrugLift >= 0.16f
        val lipsUpScore = if (jawOpen > 0.22f || smileScore > 0.42f || pucker > 0.76f || !hasIntentionalUpwardMove) {
            0f
        } else {
            max(geomLipLift * 0.90f + shrugLift * 0.30f, min(shrugLift, geomLipLift * 1.8f + 0.12f))
                .coerceIn(0f, 1f)
        }

        val lipThresh = getLipBlockThreshold()
        if (lipsUpScore >= lipThresh) {
            blinkBlockedUntil = nowMs + 140L
        }
        val blinkBlocked = nowMs < blinkBlockedUntil
        if (blinkBlocked) {
            eyesClosedNow = false
            closedStartedAt = 0L
            actionFiredThisClosure = true
        }

        // High-gain EAR closure: even a 38% drop in vertical eyelid gap reaches 1.0!
        val earCloseL = ((neutralOpenEarL - curEarL) / max(0.045f, neutralOpenEarL * 0.38f)).coerceIn(0f, 1f)
        val earCloseR = ((neutralOpenEarR - curEarR) / max(0.045f, neutralOpenEarR * 0.38f)).coerceIn(0f, 1f)
        val sensBlinkL = max(rawBlinkL, earCloseL)
        val sensBlinkR = max(rawBlinkR, earCloseR)
        // Weighted toward stronger eye so camera angle / hair / glasses never suppress a real blink
        val sensBlinkComposite = max(sensBlinkL, sensBlinkR) * 0.60f + min(sensBlinkL, sensBlinkR) * 0.40f
        val frameBlinkRise = sensBlinkComposite - prevSensBlink
        prevSensBlink = sensBlinkComposite

        // Adapt open-eye baselines ONLY while eyes are clearly open and head is steady
        if (!eyesClosedNow && abs(yawVel) < 0.22f && abs(pitchVel) < 0.22f) {
            neutralYaw = neutralYaw * 0.96f + rawYaw * 0.04f
            neutralPitch = neutralPitch * 0.96f + rawPitch * 0.04f

            if (jawOpen < 0.12f && smileScore < 0.22f && lipsUpScore < lipThresh * 0.50f) {
                neutralNoseLipRatio = neutralNoseLipRatio * 0.975f + curNoseLipRatio * 0.025f
                neutralShrugLower = neutralShrugLower * 0.975f + shrugLower * 0.025f
                neutralShrugUpper = neutralShrugUpper * 0.975f + shrugUpper * 0.025f
            }
            if (!browLatched && browEvalStartAt == 0L &&
                rawBrowOuterL < 0.25f && rawBrowOuterR < 0.25f && rawBrowInner < 0.25f
            ) {
                neutralBrowL = neutralBrowL * 0.97f + rawBrowOuterL * 0.03f
                neutralBrowR = neutralBrowR * 0.97f + rawBrowOuterR * 0.03f
                neutralBrowInner = neutralBrowInner * 0.97f + rawBrowInner * 0.03f
                neutralGeomBrowL = neutralGeomBrowL * 0.97f + curGeomBrowL * 0.03f
                neutralGeomBrowR = neutralGeomBrowR * 0.97f + curGeomBrowR * 0.03f
            }
            if (frameBlinkRise < 0.03f && (rawBlinkL + rawBlinkR) * 0.5f < 0.22f) {
                // Fast expand upward if eyes open wider; gentle drift if eyes relax slightly
                val alphaL = if (curEarL > neutralOpenEarL) 0.12f else 0.025f
                val alphaR = if (curEarR > neutralOpenEarR) 0.12f else 0.025f
                neutralOpenEarL = neutralOpenEarL * (1f - alphaL) + curEarL.coerceIn(0.13f, 0.46f) * alphaL
                neutralOpenEarR = neutralOpenEarR * (1f - alphaR) + curEarR.coerceIn(0.13f, 0.46f) * alphaR
                restingBlinkBaseline = (restingBlinkBaseline * 0.95f + sensBlinkComposite * 0.05f).coerceIn(0.01f, 0.22f)
            }
        }

        // Per-brow lift signals
        val geomLiftL = max(0f, (curGeomBrowL - neutralGeomBrowL) * 7.2f)
        val geomLiftR = max(0f, (curGeomBrowR - neutralGeomBrowR) * 7.2f)
        val liftL = max(max(0f, rawBrowOuterL - neutralBrowL), geomLiftL)
        val liftR = max(max(0f, rawBrowOuterR - neutralBrowR), geomLiftR)
        val liftInner = max(0f, rawBrowInner - neutralBrowInner)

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
            sensBlinkComposite = sensBlinkComposite,
            frameBlinkRise = frameBlinkRise,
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

        val longBlinkHeldMs = if (eyesClosedNow && closedStartedAt > 0L) {
            nowMs - closedStartedAt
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
                blinkLeft = sensBlinkL,
                blinkRight = sensBlinkR,
                lipsUpScore = lipsUpScore,
                blinkBlocked = blinkBlocked,
                gazeX = gazeX,
                lookLeftArmed = (lookLeftArmedAt > 0L && nowMs - lookLeftArmedAt <= 850L),
                browLeftLift = liftL,
                browRightLift = liftR,
                smileScore = smileScore,
                smileHoldMs = smileHoldDuration,
                longBlinkHeldMs = longBlinkHeldMs,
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

    private fun fireShortBlinkAction(now: Long, activeSheet: SheetState) {
        blinkCooldownUntil = now + 130L
        when (activeSheet) {
            SheetState.SEND -> {
                emit("BLINK · NEXT RECIPIENT", "FACE", ReelsAction.SEND_SELECT_NEXT, now)
            }
            SheetState.COMMENTS -> {
                emit("BLINK · COMMENTS DOWN", "FACE", ReelsAction.BLINK_SCROLL_DOWN, now)
            }
            SheetState.NONE -> {
                emit("BLINK · NEW REEL (DOWN)", "FACE", ReelsAction.BLINK_SCROLL_DOWN, now)
            }
        }
    }

    private fun fireLongBlinkAction(now: Long, activeSheet: SheetState) {
        blinkCooldownUntil = now + 220L
        when (activeSheet) {
            SheetState.SEND -> {
                emit("LONG BLINK · PREV RECIPIENT", "FACE", ReelsAction.SEND_SELECT_PREV, now)
            }
            SheetState.COMMENTS -> {
                emit("LONG BLINK · CLOSE COMMENTS", "FACE", ReelsAction.BLINK_SCROLL_UP, now)
            }
            SheetState.NONE -> {
                emit("LONG BLINK · OLD REEL (UP)", "FACE", ReelsAction.BLINK_SCROLL_UP, now)
            }
        }
    }

    private fun evaluateFacialGestures(
        now: Long,
        activeSheet: SheetState,
        sensBlinkComposite: Float,
        frameBlinkRise: Float,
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
        val headMovingFast = abs(yawVel) > 0.70f || abs(pitchVel) > 0.70f

        // 0. SMILE FOR 1 FULL SECOND ON SEND LIST ONLY -> Hit Send Button Once
        if (activeSheet == SheetState.SEND) {
            if (smileScore >= 0.48f) {
                if (smileStartAt == 0L) {
                    smileStartAt = now
                } else if (!smileFiredForHold && now - smileStartAt >= 1000L) {
                    smileFiredForHold = true
                    emit("1S SMILE · SEND REEL", "FACE", ReelsAction.SEND_CONFIRM, now)
                    return
                }
            } else if (smileScore < 0.30f) {
                smileStartAt = 0L
                smileFiredForHold = false
            }
        } else {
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
                    eyesClosedNow = false
                    actionFiredThisClosure = true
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

        // B. NOD (Up or Down) -> Press Like Button (main Reel screen)
        if (activeSheet == SheetState.NONE && now >= nodCooldownUntil && abs(relYaw) < 0.11f && abs(yawVel) < 0.45f) {
            val refPitchSample = samples.firstOrNull { now - it.t in 45L..175L }
            if (refPitchSample != null) {
                val dt = (now - refPitchSample.t) / 1000f
                val dPitch = samples.last().pitch - refPitchSample.pitch
                val vPitch = dPitch / dt
                val dYaw = abs(samples.last().yaw - refPitchSample.yaw)

                if (abs(dPitch) > 0.082f && abs(vPitch) > 0.72f && dYaw < abs(dPitch) * 0.70f) {
                    nodCooldownUntil = now + 680L
                    eyesClosedNow = false
                    actionFiredThisClosure = true
                    val dir = if (dPitch > 0f) "DOWN" else "UP"
                    emit("NOD $dir · LIKE REEL", "FACE", ReelsAction.LIKE_REEL, now)
                    return
                }
            }
        }

        // C. LOOK LEFT, THEN LOOK RIGHT -> Save & Return / Unsave
        val headSteadyForGaze = abs(relYaw) < 0.105f && abs(yawVel) < 0.40f && abs(pitchVel) < 0.42f
        if (activeSheet == SheetState.NONE && headSteadyForGaze && !eyesClosedNow && now >= saveCooldownUntil) {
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
        //    - BOTH Eyebrows Raised -> 2x Speed (1.5s hold + slide down)
        //    - ONE Eyebrow Raised ONLY -> Open / Close Send List
        val maxSideLift = max(liftL, liftR)

        if (!headMovingFast && !eyesClosedNow) {
            if (!browLatched && now >= browCooldownUntil && (maxSideLift >= 0.145f || liftInner >= 0.32f)) {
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

                    if (now - browEvalStartAt >= 85L) {
                        val pMax = max(browPeakL, browPeakR)
                        val pMin = min(browPeakL, browPeakR)
                        val pDiff = abs(browPeakL - browPeakR)

                        val isBothBrows = (pMin >= 0.24f && pDiff < 0.22f) ||
                            (browPeakInner >= 0.38f && pMin >= 0.18f && pDiff < 0.20f)
                        val isSingleBrow = !isBothBrows &&
                            pMax >= 0.155f &&
                            pDiff >= 0.080f &&
                            pMin <= min(0.21f, pMax * 0.65f)

                        browEvalStartAt = 0L
                        if (isSingleBrow) {
                            browLatched = true
                            browBelowRestSince = 0L
                            browCooldownUntil = now + 750L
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
                            browCooldownUntil = now + 1200L
                            emit("2 EYEBROWS · 2X SPEED (1.5S)", "FACE", ReelsAction.TOGGLE_2X_SPEED, now)
                            return
                        }
                    }
                }
            } else if (browEvalStartAt > 0L && maxSideLift < 0.11f && liftInner < 0.18f) {
                browEvalStartAt = 0L
            }

            if (browLatched) {
                if (maxSideLift < 0.11f && liftInner < 0.16f) {
                    if (browBelowRestSince == 0L) browBelowRestSince = now
                    else if (now - browBelowRestSince >= 160L) {
                        browLatched = false
                        browBelowRestSince = 0L
                    }
                } else {
                    browBelowRestSince = 0L
                }
            }
        }

        // E. ULTRA-SENSITIVE BLINK SENSOR + 0.5s LONG BLINK:
        //    - Catches subtle & rapid blinks via adaptive delta above resting open-eye baseline
        //      OR frame-to-frame closing spike!
        //    - Fires Single Blink the instant the eyelid begins reopening past peak closure (~65-95ms,
        //      zero double-blink delay -> happens mid-blink while keeping Long Blink 100% separate!)
        //    - If held closed >= 0.50s, fires Long Blink (Scroll UP) once and does NOT repeat or
        //      fire a single blink when the eyes reopen!
        if (!blinkBlocked && !headMovingFast) {
            val deltaThresh = getBlinkDeltaThreshold() // default 0.11f (very sensitive!)
            val closeThresh = run { if ((!eyesClosedNow || now - closedStartedAt > 800L) && abs(frameBlinkRise) < 0.035f && sensBlinkComposite < 0.75f) restingBlinkBaseline = if (!eyesClosedNow && abs(sensBlinkComposite - restingBlinkBaseline) > 0.18f) sensBlinkComposite else restingBlinkBaseline * 0.85f + sensBlinkComposite * 0.15f; min(0.92f, restingBlinkBaseline + max(deltaThresh, 0.14f)) }
            val velocitySpikeClose = (frameBlinkRise >= 0.080f) && (sensBlinkComposite >= restingBlinkBaseline + deltaThresh * 0.72f)
            val isClosingOrClosed = (sensBlinkComposite >= closeThresh) || velocitySpikeClose

            val reopenBaselineLevel = restingBlinkBaseline + deltaThresh * 0.50f

            if (!eyesClosedNow) {
                if (isClosingOrClosed && now >= blinkCooldownUntil) {
                    eyesClosedNow = true
                    closedStartedAt = now
                    closurePeakScore = sensBlinkComposite
                    actionFiredThisClosure = false
                }
            } else {
                closurePeakScore = max(closurePeakScore, sensBlinkComposite)
                val heldMs = now - closedStartedAt
                val longBlinkTargetMs = max(500L, getLongBlinkMs())

                // 1. Long Blink (>= 0.50s continuous eye closure -> Scroll UP once, no repeat!)
                if (!actionFiredThisClosure && heldMs >= longBlinkTargetMs) {
                    actionFiredThisClosure = true
                    fireLongBlinkAction(now, activeSheet)
                    return
                }

                // 2. Eyelids starting to reopen before 0.50s -> Instant Single Blink (Scroll DOWN)!
                //    Triggers on the early opening inflection (`sensBlinkComposite` drops 28% from peak
                //    or back below reopenBaselineLevel) so there is ZERO post-blink delay!
                val peakRise = max(0.05f, closurePeakScore - restingBlinkBaseline)
                val earlyReopeningInflection = heldMs >= 16L &&
                    (sensBlinkComposite <= reopenBaselineLevel ||
                        sensBlinkComposite <= closurePeakScore - max(0.045f, peakRise * 0.34f))

                if (earlyReopeningInflection) {
                    val shouldFireSingle = !actionFiredThisClosure && heldMs < longBlinkTargetMs
                    eyesClosedNow = false
                    closedStartedAt = 0L
                    closurePeakScore = 0f
                    actionFiredThisClosure = false
                    if (shouldFireSingle) {
                        fireShortBlinkAction(now, activeSheet)
                        return
                    }
                }
            }
        }
    }

    private fun emit(label: String, source: String, action: ReelsAction, now: Long) {
        totalCount += 1
        val alert = GestureAlert(label, source, action, totalCount, now)
        latestAlert = alert
        onReelsAction(action, alert)
    }
}
