package com.emery.reelsgesture

enum class ControlMode {
    HAND,
    FACE
}

enum class SheetState {
    NONE,
    COMMENTS,
    SEND
}

enum class ReelsAction {
    NONE,
    SCROLL_OLD_UP,
    SCROLL_NEW_DOWN,
    BLINK_SCROLL_DOWN,
    BLINK_SCROLL_UP,
    LIKE_REEL,
    TOGGLE_PLAY_PAUSE,
    SAVE_AND_RETURN,
    TOGGLE_2X_SPEED,
    TOGGLE_COMMENTS,
    TOGGLE_SEND_LIST,
    SEND_SELECT_NEXT,
    SEND_SELECT_PREV,
    SEND_CONFIRM
}

data class Vec3(val x: Float, val y: Float, val z: Float)

data class HandTelemetry(
    val handedness: String,
    val handednessScore: Float,
    val handIndex: Int,
    val categoryName: String,
    val categoryScore: Float,
    val normLandmarks: List<Vec3>,
    val worldLandmarks: List<Vec3>,
    val bboxW: Float,
    val bboxH: Float,
    val pinch2D: Float,
    val pinch3DCm: Float,
    val isPinching: Boolean,
    val palmRollDeg: Float,
    val spreadCm: Float,
    val fingerExtended: BooleanArray,
    val sheetState: SheetState,
    val activeHoldLabel: String
)

data class FaceMeshSummary(
    val isPilot: Boolean,
    val bboxArea: Float,
    val keyPoints: List<Vec3>
)

data class FaceTelemetry(
    val faceCount: Int,
    val pilotAreaPct: Float,
    val blinkLeft: Float,
    val blinkRight: Float,
    val lipsUpScore: Float,
    val blinkBlocked: Boolean,
    val gazeX: Float,
    val lookLeftArmed: Boolean,
    val browLeftLift: Float,
    val browRightLift: Float,
    val smileScore: Float,
    val smileHoldMs: Long,
    val longBlinkHeldMs: Long,
    val headYaw: Float,
    val headPitch: Float,
    val sheetState: SheetState,
    val meshes: List<FaceMeshSummary>
)

data class GestureAlert(
    val label: String,
    val sourceTag: String,
    val action: ReelsAction,
    val count: Int,
    val timestampMs: Long
)

data class TelemetryFrame(
    val mode: ControlMode,
    val hands: List<HandTelemetry>,
    val face: FaceTelemetry?,
    val inferenceMs: Long,
    val delegateName: String,
    val frameWidth: Int,
    val frameHeight: Int,
    val activeAlert: GestureAlert?
)
