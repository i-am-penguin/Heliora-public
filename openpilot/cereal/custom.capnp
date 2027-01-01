using Cxx = import "/include/c++.capnp";
$Cxx.namespace("cereal");

@0xb526ba661d550a59;

# custom.capnp: a home for empty structs reserved for custom forks
# These structs are guaranteed to remain reserved and empty in mainline
# cereal, so use these if you want custom events in your fork.

# DO rename the structs
# DON'T change the identifier (e.g. @0x81c2f05a394cf4af)

# NOTE: Requires scons cereal rebuild on device / ARM CI before C++ consumers read this struct.
struct HelioraMultiCamState @0x81c2f05a394cf4af {
  active @0 :Bool;
  tapboxLatencyMs @1 :Float32;
  onlineCameraMask @2 :UInt16;
  leftLaneY @3 :Float32;
  leftLaneConf @4 :Float32;
  rightLaneY @5 :Float32;
  rightLaneConf @6 :Float32;
  laneCenterCorrectionM @7 :Float32;
  leftGapM @8 :Float32;
  rightGapM @9 :Float32;
  leftThreatScale @10 :Float32;
  rightThreatScale @11 :Float32;
  leftLaneChangeBlocked @12 :Bool;
  rightLaneChangeBlocked @13 :Bool;
  fallbackReason @14 :Text;
  leftOccupied @15 :Bool;
  rightOccupied @16 :Bool;
  cutInPresent @17 :Bool;
  cutInDRelM @18 :Float32;
  cutInVLeadMps @19 :Float32;
  cutInConfidence @20 :Float32;
  rearCrossActive @21 :Bool;
  rearCrossClosingMps @22 :Float32;
  canVisionActive @23 :Bool;
  leftBlindspotLevel @24 :UInt8;
  rightBlindspotLevel @25 :UInt8;
  sideCollisionWarning @26 :UInt8;
  sideCollisionAvoid @27 :UInt8;
  laneDepartureWarning @28 :UInt8;
  autoLaneChangeState @29 :UInt8;
  lssState @30 :UInt8;
  fusedSpeedLimit @31 :Float32;
  visionSpeedLimit @32 :Float32;
  accSpeedLimitMph @33 :Float32;
  resolvedSpeedLimitKph @34 :Float32;
  stopLineDistM @35 :Float32;
  trafficLightColor @36 :UInt8;
  longCollisionWarning @37 :UInt8;
  accReport @38 :UInt8;
  stopSignAhead @39 :Bool;
  trafficLightAhead @40 :Bool;
  leftSideCollision @41 :Bool;
  rightSideCollision @42 :Bool;
  keepAwayDuringLaneChange @43 :Bool;
  lateralShiftM @44 :Float32;  # shift in the lane asked of the model, + = left, without CameraOffset
}

# HelioraObjectTracks is the shared detector output for road/wide cameras and,
# when present, Tesla side-camera fusion (cloud/side-fusion / feature/multicam).
# CustomReserved0 / @107 remains available for HelioraMultiCamState.
struct HelioraObjectTracks @0xaedffd8f31e7b55d {
  available @0 :Bool;
  modelName @1 :Text;
  modelLicense @2 :Text;
  inferenceMs @3 :Float32;
  fallbackReason @4 :Text;
  frameAgeMs @5 :Float32;
  tracks @6 :List(Track);
  stopSigns @7 :List(StopSign);  # seen in this one frame, whether or not they are meant for us

  enum Class {
    unknown @0;
    pedestrian @1;
    cyclist @2;
    vehicle @3;
    animal @4;
    debris @5;
    cone @6;
  }

  enum Camera {
    unknown @0;
    road @1;
    wideRoad @2;
    leftRepeater @3;
    rightRepeater @4;
    leftPillar @5;
    rightPillar @6;
    rear @7;
  }

  struct Track {
    trackId @0 :UInt32;
    class @1 :Class;
    dRel @2 :Float32;       # m ahead of ego, camera-geometry range
    yRel @3 :Float32;       # m, openpilot sign: +left
    vLead @4 :Float32;      # m/s absolute longitudinal
    vLat @5 :Float32;       # m/s, +left
    dRelStd @6 :Float32;
    yRelStd @7 :Float32;
    prob @8 :Float32;
    sourceCamera @9 :Camera;
    occluded @10 :Bool;
  }

  struct StopSign {
    distance @0 :Float32;   # m ahead of the camera, for a sign 0.75 m wide
    right @1 :Float32;      # m, positive to the right, like modelV2.position.y
    aspect @2 :Float32;     # width / height, narrow when it faces another road
    prob @3 :Float32;
    red @4 :Float32;        # of the sign's face
    corners @5 :Float32;    # 0 when they are part of the sign, 1 when they are background
    kind @6 :Kind;

    enum Kind {
      stop @0;
      giveWay @1;
      stopArm @2;  # on the side of a school bus
    }
  }
}

# Speed bumps seen by the road camera in one frame, nearest first. Written by bumpd.
struct HelioraSpeedBumps @0xf35cc4560bbf6ec2 {
  available @0 :Bool;           # false when no model is loaded or no frame arrived
  fallbackReason @1 :Text;
  timestampSof @2 :UInt64;      # when the camera frame was taken
  inferenceMs @3 :Float32;
  bumps @4 :List(Bump);

  struct Bump {
    distance @0 :Float32;       # m ahead of the camera
    yLeft @1 :Float32;          # m, positive to the right, like modelV2.position.y
    yRight @2 :Float32;
    prob @3 :Float32;
  }
}

# Free road to the left and right of the driven path, seen by the road camera in one frame. Written by roadd.
struct HelioraRoadEdges @0xda96579883444c35 {
  available @0 :Bool;           # false when no model is loaded or no frame arrived
  fallbackReason @1 :Text;
  timestampSof @2 :UInt64;      # when the camera frame was taken
  inferenceMs @3 :Float32;
  distances @4 :List(Float32);  # m ahead of the camera
  left @5 :List(Float32);       # m, positive to the right, like modelV2.position.y. NaN where no edge is in view
  right @6 :List(Float32);
  clearTo @7 :Float32;          # m, the driven path is free road up to here, at most the last of distances. 0 if not even the first
  blockedByObject @8 :Bool;     # a vehicle or person stands at clearTo, rather than a kerb, sand or a shadow
}

struct CustomReserved4 @0x80ae746ee2596b11 {
}

struct CustomReserved5 @0xa5cd762cd951a455 {
}

struct CustomReserved6 @0xf98d843bfd7004a3 {
}

struct CustomReserved7 @0xb86e6369214c01c8 {
}

# Whether the microphone hears an emergency vehicle. Written by sirend. It never holds any sound.
struct HelioraSiren @0xf416ec09499d9d19 {
  available @0 :Bool;           # false when no model is loaded, the microphone is silent or the detectors are paused
  fallbackReason @1 :Text;
  heard @2 :Bool;
  score @3 :Float32;            # of the last second, 0 to 1. Not a probability
  inferenceMs @4 :Float32;
}

# How well the road camera sees. Written by visibilityd.
struct HelioraVisibility @0xa1680744031fdb2d {
  available @0 :Bool;
  fallbackReason @1 :Text;
  view @2 :View;
  contrast @3 :Float32;         # around the horizon, in the last frame

  enum View {
    good @0;
    poor @1;                    # less than about 300 m in fog
    veryPoor @2;                # less than about 100 m
  }
}

struct CustomReserved10 @0xcb9fd56c7057593a {
}

struct CustomReserved11 @0xc2243c65e0340384 {
}

struct CustomReserved12 @0x9ccdc8676701b412 {
}

struct CustomReserved13 @0xcd96dafb67a082d0 {
}

struct CustomReserved14 @0xb057204d7deadf3f {
}

struct CustomReserved15 @0xbd443b539493bc68 {
}

struct CustomReserved16 @0xfc6241ed8877b611 {
}

struct CustomReserved17 @0xa30662f84033036c {
}

struct CustomReserved18 @0xc86a3d38d13eb3ef {
}

struct CustomReserved19 @0xa4f1eb3323f5f582 {
}
