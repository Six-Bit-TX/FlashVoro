// FlashVoro modifications to Power Foam. See NOTICE for attribution.
#pragma once
#include <optix.h>
#include <vector_types.h>
struct SeedParams {
    OptixTraversableHandle geometry;
    const int* ids;
    const float4* spheres;
    const int* offsets;
    const unsigned long long* planes;
    float3 eye, right, up, forward;
    unsigned width, height;
    const unsigned long long* normals;
    const unsigned long long* sites;
    const unsigned short* colors;
    const int* neighbors;
    float3* image;
    int nsites;
    float stop_logt;
};
