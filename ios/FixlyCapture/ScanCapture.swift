import ARKit
import UIKit

struct ScanFrameMetadata: Codable {
    let timestamp: TimeInterval
    let intrinsics: [[Float]]
    let cameraTransform: [[Float]]
    let hasSceneDepth: Bool
}

/// Extracts real camera metadata from ARKit. The host app owns networking and consent.
final class ScanCapture: NSObject, ARSessionDelegate {
    let session = ARSession()
    private(set) var latestMetadata: ScanFrameMetadata?

    override init() {
        super.init()
        session.delegate = self
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let intrinsics = matrixRows(frame.camera.intrinsics)
        let transform = matrixRows(frame.camera.transform)
        latestMetadata = ScanFrameMetadata(
            timestamp: frame.timestamp,
            intrinsics: intrinsics,
            cameraTransform: transform,
            hasSceneDepth: frame.sceneDepth != nil
        )
    }

    private func matrixRows(_ matrix: simd_float3x3) -> [[Float]] {
        [0, 1, 2].map { row in [matrix.columns.0[row], matrix.columns.1[row], matrix.columns.2[row]] }
    }

    private func matrixRows(_ matrix: simd_float4x4) -> [[Float]] {
        [0, 1, 2, 3].map { row in [matrix.columns.0[row], matrix.columns.1[row], matrix.columns.2[row], matrix.columns.3[row]] }
    }
}
