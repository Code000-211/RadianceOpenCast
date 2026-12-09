/* opencast_plugin.h -- Radiance ABI-49 kernel plugin registry & out-of-tree `.ocast` runtime. */
#pragma once

#include "ocast_format.h"
#include "opencast_kernels.h"
#include "rad_abi.h"

#define OPENCAST_N_OPS 4

int                  opencast_schema_count();
const RadOpSchema*   opencast_schema_at(int i);
RadKernelInfo        opencast_make_row(int op, RadLaunchFn launch, int domain, int priority,
                                       const char* name);

/* Out-of-tree runtime `.ocast` bundle cache (configured via OPENCAST_BUNDLE / OPENCAST_PROFILE). */
namespace ocast {
struct RuntimeBundle {
    bool        attempted = false;
    bool        loaded    = false;
    std::string path;
    std::string active_profile;
    BundleFile  file;
};
const RuntimeBundle& runtime_bundle();
}  /* namespace ocast */
