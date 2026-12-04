import ARKit
import UIKit

/// iPhone/iPad capture component for an existing Xcode app. It uses depth only when ARKit supports it.
final class DepthCapture: NSObject, ARSessionDelegate {
    let session = ARSession()
    private(set) var supportsSceneDepth = false

    override init() {
        super.init()
        session.delegate = self
        supportsSceneDepth = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }

    func start() {
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity
        if supportsSceneDepth { configuration.frameSemantics.insert(.sceneDepth) }
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        // The host iOS app must upload captured RGB, intrinsics, camera transform, and optional sceneDepth.
        // No values are estimated here when depth is unavailable.
    }
}
