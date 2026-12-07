from scene.object import Object3D
from scene.camera import CameraExtrinsics
from typing import Self, Optional

class Scene:
    def __init__(self):
        self.ambient_color = "#ffffff"
        self.gravity = -9.81
        self.time_scale = 1.0
        self.near_clip_plane = 0.1
        self.far_clip_plane = 100.0
        self.skybox_rotation = 0.0
        self.camera_height = 0.0  # eye height above ground in metres; 0 = not set
        self.eye_height_meters = 1.8  # target world-space depth of the terrain center below the viewer
        self.terrain_center_y = 0.0   # world-space Y of the terrain surface directly below the capture point
        self.extrinsics = CameraExtrinsics.identity()
        # How far the capture camera looked down (positive) or up from level, in degrees. The
        # panorama is levelled by it (PanoramaStage), so the world and `extrinsics` are level
        # and the photograph's own view is `extrinsics` pitched by this.
        self.capture_pitch_deg = 0.0
        self.objects = []
        self.skybox = ""
        self.lighting = None  # Optional[SceneLighting]
        # Optional grass field (pipeline/grass_cover/grass_field.py): image asset
        # keys and blade parameters, in the terrain grid's own frame.
        self.grass_field = None  # Optional[dict]
        # Haze for the client's fog (pipeline/lighting/exposure_fit.py): the plan's
        # haze distances and the skybox's own horizon colour.
        self.atmosphere = None  # Optional[dict]
        # Runtime motion (pipeline/scene_motion): wind, the water's flow map, the
        # sky's drift and each kind of plant's sway. Objects carry their own.
        self.motion = None  # Optional[dict]

    def add_object(self, object: Object3D):
        self.objects.append(object)

    def encode(self):
        return {
            "ambientColor":  self.ambient_color,
            "gravity":       self.gravity,
            "timeScale":     self.time_scale,
            "nearClipPlane": self.near_clip_plane,
            "farClipPlane":  self.far_clip_plane,
            "objects":       [obj.encode() for obj in self.objects],
            "extrinsics":    self.extrinsics.encode(),
            "skybox":         self.skybox,
            "skyboxRotation": self.skybox_rotation,
            "cameraHeight":   self.camera_height,
            "eyeHeightMeters": self.eye_height_meters,
            "terrainCenterY":  self.terrain_center_y,
            "capturePitchDeg": self.capture_pitch_deg,
            "lighting":       self.lighting.encode() if self.lighting is not None else None,
            "grassField":     self.grass_field,
            "atmosphere":     self.atmosphere,
            "motion":         self.motion,
        }

    @classmethod
    def decode(cls, data: dict) -> Self:
        from scene.lighting import SceneLighting
        obj = cls()
        obj.ambient_color   = data["ambientColor"]
        obj.gravity         = data["gravity"]
        obj.time_scale      = data["timeScale"]
        obj.near_clip_plane = data.get("nearClipPlane", 0.1)
        obj.far_clip_plane  = data.get("farClipPlane", 100.0)
        obj.extrinsics      = CameraExtrinsics.decode(data["extrinsics"])
        obj.objects         = [Object3D.decode(o) for o in data["objects"]]
        obj.skybox          = data["skybox"]
        obj.skybox_rotation = data.get("skyboxRotation", 0.0)
        obj.camera_height   = data.get("cameraHeight", 0.0)
        obj.eye_height_meters = data.get("eyeHeightMeters", 1.8)
        obj.terrain_center_y  = data.get("terrainCenterY", 0.0)
        obj.capture_pitch_deg = float(data.get("capturePitchDeg", 0.0) or 0.0)
        lighting_data       = data.get("lighting")
        obj.lighting        = SceneLighting.decode(lighting_data) if lighting_data else None
        obj.grass_field     = data.get("grassField")
        obj.atmosphere      = data.get("atmosphere")
        obj.motion          = data.get("motion")
        return obj