/* Print the values of the NVIDIA headers that lisp/nelisp-gpu-nv-abi.el copies.
   Compile against open-gpu-kernel-modules, tag 550.163.01 (see `make nv-abi-check').  */

#include <stddef.h>
#include <stdio.h>

#include "nvtypes.h"
#include "nvlimits.h"
#include "nvUnixVersion.h"
#include "nvos.h"
#include "nv_escape.h"
#include "nv-ioctl-numbers.h"
#include "nv-ioctl.h"
#include "class/cl0000.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/clc06f.h"
#include "class/clc0b5.h"
#include "class/clc0c0.h"
#include "class/clc1b5.h"
#include "class/clc1c0.h"
#include "ctrl/ctrl0000/ctrl0000gpu.h"
#include "ctrl/ctrl0080/ctrl0080gpu.h"
#include "ctrl/ctrl2080/ctrl2080fb.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrl2080/ctrl2080mc.h"

#define CONSTANT(name) printf ("const %s %llu\n", #name, (unsigned long long) (name))
#define STRUCT(type) printf ("struct %s %zu\n", #type, sizeof (type))
#define FIELD(type, field) \
  printf ("field %s %s %zu %zu\n", #type, #field, offsetof (type, field), sizeof (((type *) 0)->field))

int
main (void)
{
  printf ("string NV_VERSION_STRING %s\n", NV_VERSION_STRING);

  CONSTANT (NV_IOCTL_MAGIC);
  CONSTANT (NV_ESC_RM_FREE);
  CONSTANT (NV_ESC_RM_CONTROL);
  CONSTANT (NV_ESC_RM_ALLOC);
  CONSTANT (NV_ESC_CARD_INFO);
  CONSTANT (NV_ESC_CHECK_VERSION_STR);
  CONSTANT (NV_RM_API_VERSION_CMD_QUERY);
  CONSTANT (NV_MAX_DEVICES);
  CONSTANT (NV01_ROOT_CLIENT);
  CONSTANT (NV01_DEVICE_0);
  CONSTANT (NV20_SUBDEVICE_0);
  CONSTANT (PASCAL_CHANNEL_GPFIFO_A);
  CONSTANT (PASCAL_COMPUTE_A);
  CONSTANT (PASCAL_COMPUTE_B);
  CONSTANT (PASCAL_DMA_COPY_A);
  CONSTANT (PASCAL_DMA_COPY_B);
  CONSTANT (NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2);
  CONSTANT (NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2);
  CONSTANT (NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE);
  CONSTANT (NV2080_CTRL_CMD_GPU_GET_NAME_STRING);
  CONSTANT (NV2080_CTRL_GPU_GET_NAME_STRING_FLAGS_TYPE_ASCII);
  CONSTANT (NV2080_GPU_MAX_NAME_STRING_LENGTH);
  CONSTANT (NV2080_CTRL_CMD_MC_GET_ARCH_INFO);
  CONSTANT (NV2080_CTRL_CMD_FB_GET_INFO_V2);
  CONSTANT (NV2080_CTRL_FB_INFO_INDEX_BAR1_SIZE);
  CONSTANT (NV2080_CTRL_FB_INFO_INDEX_TOTAL_RAM_SIZE);

  STRUCT (nv_ioctl_rm_api_version_t);
  FIELD (nv_ioctl_rm_api_version_t, cmd);
  FIELD (nv_ioctl_rm_api_version_t, reply);
  FIELD (nv_ioctl_rm_api_version_t, versionString);

  STRUCT (nv_ioctl_card_info_t);
  FIELD (nv_ioctl_card_info_t, valid);
  FIELD (nv_ioctl_card_info_t, pci_info.domain);
  FIELD (nv_ioctl_card_info_t, pci_info.bus);
  FIELD (nv_ioctl_card_info_t, pci_info.slot);
  FIELD (nv_ioctl_card_info_t, pci_info.function);
  FIELD (nv_ioctl_card_info_t, pci_info.vendor_id);
  FIELD (nv_ioctl_card_info_t, pci_info.device_id);
  FIELD (nv_ioctl_card_info_t, gpu_id);
  FIELD (nv_ioctl_card_info_t, minor_number);

  STRUCT (NVOS00_PARAMETERS);
  FIELD (NVOS00_PARAMETERS, hRoot);
  FIELD (NVOS00_PARAMETERS, hObjectParent);
  FIELD (NVOS00_PARAMETERS, hObjectOld);
  FIELD (NVOS00_PARAMETERS, status);

  STRUCT (NVOS21_PARAMETERS);
  FIELD (NVOS21_PARAMETERS, hRoot);
  FIELD (NVOS21_PARAMETERS, hObjectParent);
  FIELD (NVOS21_PARAMETERS, hObjectNew);
  FIELD (NVOS21_PARAMETERS, hClass);
  FIELD (NVOS21_PARAMETERS, pAllocParms);
  FIELD (NVOS21_PARAMETERS, paramsSize);
  FIELD (NVOS21_PARAMETERS, status);

  STRUCT (NVOS54_PARAMETERS);
  FIELD (NVOS54_PARAMETERS, hClient);
  FIELD (NVOS54_PARAMETERS, hObject);
  FIELD (NVOS54_PARAMETERS, cmd);
  FIELD (NVOS54_PARAMETERS, flags);
  FIELD (NVOS54_PARAMETERS, params);
  FIELD (NVOS54_PARAMETERS, paramsSize);
  FIELD (NVOS54_PARAMETERS, status);

  STRUCT (NV0080_ALLOC_PARAMETERS);
  FIELD (NV0080_ALLOC_PARAMETERS, deviceId);

  STRUCT (NV2080_ALLOC_PARAMETERS);
  FIELD (NV2080_ALLOC_PARAMETERS, subDeviceId);

  STRUCT (NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS);
  FIELD (NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS, gpuId);
  FIELD (NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS, deviceInstance);
  FIELD (NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS, subDeviceInstance);

  STRUCT (NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS);
  FIELD (NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS, numClasses);
  FIELD (NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS, classList);

  STRUCT (NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS);
  FIELD (NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS, gpuNameStringFlags);
  FIELD (NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS, gpuNameString.ascii);

  STRUCT (NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS);
  FIELD (NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS, architecture);
  FIELD (NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS, implementation);

  STRUCT (NV2080_CTRL_FB_GET_INFO_V2_PARAMS);
  FIELD (NV2080_CTRL_FB_GET_INFO_V2_PARAMS, fbInfoListSize);
  FIELD (NV2080_CTRL_FB_GET_INFO_V2_PARAMS, fbInfoList);

  STRUCT (NV2080_CTRL_FB_INFO);
  FIELD (NV2080_CTRL_FB_INFO, index);
  FIELD (NV2080_CTRL_FB_INFO, data);
  return 0;
}
