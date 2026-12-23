#pragma once

// Enable MIOpen Beta APIs including miopenSetTensorDescriptorV2 which supports
// 64-bit tensor dimensions/strides for large tensors (numel > INT32_MAX).
// Reference: https://github.com/ROCm/MIOpen/pull/2838
#ifndef MIOPEN_BETA_API
#define MIOPEN_BETA_API 1
#endif

#include <miopen/miopen.h>
#include <miopen/version.h>

// DTK publishes Find Mode in MIOpen 2.20. Upstream publishes it in 3.4.
#if defined(PYTORCH_DTK_VERSION)
#define AT_MIOPEN_HAS_CONVOLUTION_FIND_MODE \
  (MIOPEN_VERSION_MAJOR > 2 || (MIOPEN_VERSION_MAJOR == 2 && MIOPEN_VERSION_MINOR >= 20))
#else
#define AT_MIOPEN_HAS_CONVOLUTION_FIND_MODE \
  (MIOPEN_VERSION_MAJOR > 3 || (MIOPEN_VERSION_MAJOR == 3 && MIOPEN_VERSION_MINOR >= 4))
#endif

#if !AT_MIOPEN_HAS_CONVOLUTION_FIND_MODE
// from miopen_internal.h
extern "C" {

typedef enum
{
    miopenConvolutionFindModeNormal        = 1, /*!< Normal mode */
} miopenConvolutionFindMode_t;

miopenStatus_t miopenSetConvolutionFindMode(
    miopenConvolutionDescriptor_t convDesc,
    miopenConvolutionFindMode_t findMode);
}
#endif

#undef AT_MIOPEN_HAS_CONVOLUTION_FIND_MODE
