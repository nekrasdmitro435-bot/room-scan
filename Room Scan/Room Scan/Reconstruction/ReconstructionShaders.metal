//
//  ReconstructionShaders.metal
//  Room Scan
//
//  Metal compute kernels optimized for Apple A16 Bionic (5-core GPU):
//  1. Edge-preserving bilateral filter for monocular / depth maps.
//  2. Depth map backprojection with surface normal estimation and confidence filtering.
//  3. Multi-view texture projection viewpoint scoring.
//

#include <metal_stdlib>
using namespace metal;

struct DepthParams {
    uint width;
    uint height;
    float fx;
    float fy;
    float cx;
    float cy;
    float fullWidth;
    float fullHeight;
    float minDepth;
    float maxDepth;
    float minConfidence;
    float _pad;
    float4x4 cameraToWorld;
};

/// Compact 32-byte GPU output layout (exact match with Swift SIMD4<Float> pair):
/// - positionAndConfidence.xyz = world position, .w = confidence (0 = invalid)
/// - normalAndPad.xyz = unit surface normal, .w = 0
struct BackprojectedPoint {
    float4 positionAndConfidence;
    float4 normalAndPad;
};

/// Edge-preserving 5x5 bilateral filter for depth maps before fusion.
kernel void bilateralFilterDepth(
    device const float *inDepth       [[buffer(0)]],
    device float *outDepth            [[buffer(1)]],
    constant uint2 &dims              [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    if (gid.x >= dims.x || gid.y >= dims.y) return;

    uint idx = gid.y * dims.x + gid.x;
    float center = inDepth[idx];
    if (center <= 0.05f || !isfinite(center)) {
        outDepth[idx] = 0.0f;
        return;
    }

    float sigmaSpace = 2.0f;
    float sigmaRange = max(0.05f, center * 0.06f);
    float invTwoSpaceSq = 0.5f / (sigmaSpace * sigmaSpace);
    float invTwoRangeSq = 0.5f / (sigmaRange * sigmaRange);

    float sum = 0.0f;
    float weightSum = 0.0f;

    int ix = int(gid.x);
    int iy = int(gid.y);
    int w = int(dims.x);
    int h = int(dims.y);

    for (int dy = -2; dy <= 2; ++dy) {
        int ny = clamp(iy + dy, 0, h - 1);
        for (int dx = -2; dx <= 2; ++dx) {
            int nx = clamp(ix + dx, 0, w - 1);
            float sample = inDepth[ny * w + nx];
            if (sample <= 0.05f || !isfinite(sample)) continue;

            float ds = float(dx * dx + dy * dy);
            float dr = sample - center;
            float weight = exp(-ds * invTwoSpaceSq - (dr * dr) * invTwoRangeSq);
            sum += sample * weight;
            weightSum += weight;
        }
    }

    outDepth[idx] = (weightSum > 1e-4f) ? (sum / weightSum) : center;
}

static inline float3 backprojectPixel(
    uint px,
    uint py,
    float depthVal,
    float sx,
    float sy,
    constant DepthParams &params
) {
    float u = (float(px) + 0.5f) * sx;
    float v = (float(py) + 0.5f) * sy;
    float3 cam = float3(
        (u - params.cx) * depthVal / max(params.fx, 1.0f),
        (params.cy - v) * depthVal / max(params.fy, 1.0f),
        -depthVal
    );
    float4 world = params.cameraToWorld * float4(cam, 1.0f);
    return world.xyz;
}

/// Backprojects valid depth pixels into world space and estimates surface normals
/// from finite depth differences in a single GPU pass.
kernel void backprojectDepthToWorld(
    device const float *depths            [[buffer(0)]],
    device const float *confidence        [[buffer(1)]],
    device BackprojectedPoint *outPoints  [[buffer(2)]],
    constant DepthParams &params          [[buffer(3)]],
    uint2 gid                             [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    uint idx = gid.y * params.width + gid.x;
    float d = depths[idx];
    float conf = confidence[idx];

    BackprojectedPoint invalid;
    invalid.positionAndConfidence = float4(0.0f, 0.0f, 0.0f, 0.0f);
    invalid.normalAndPad = float4(0.0f, 1.0f, 0.0f, 0.0f);

    if (d < params.minDepth || d > params.maxDepth || conf < params.minConfidence || !isfinite(d)) {
        outPoints[idx] = invalid;
        return;
    }

    float sx = params.fullWidth / float(params.width);
    float sy = params.fullHeight / float(params.height);

    float3 pCenter = backprojectPixel(gid.x, gid.y, d, sx, sy, params);

    uint rx = min(gid.x + 1, params.width - 1);
    uint dy = min(gid.y + 1, params.height - 1);
    float dRight = depths[gid.y * params.width + rx];
    float dDown = depths[dy * params.width + gid.x];

    float3 normal = float3(0.0f, 1.0f, 0.0f);
    if (dRight > params.minDepth && dDown > params.minDepth) {
        float3 pRight = backprojectPixel(rx, gid.y, dRight, sx, sy, params);
        float3 pDown = backprojectPixel(gid.x, dy, dDown, sx, sy, params);
        float3 crossVec = cross(pDown - pCenter, pRight - pCenter);
        float len = length(crossVec);
        if (len > 1e-5f) {
            normal = crossVec / len;
        }
    }

    BackprojectedPoint result;
    result.positionAndConfidence = float4(pCenter, conf);
    result.normalAndPad = float4(normal, 0.0f);
    outPoints[idx] = result;
}
