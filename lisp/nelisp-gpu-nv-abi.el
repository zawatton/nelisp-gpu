;;; nelisp-gpu-nv-abi.el --- NVIDIA kernel interface, driver 550.163.01 -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Commentary:

;; Request numbers, class and control numbers, structure sizes and field
;; offsets for NVIDIA driver 550.163.01 and no other version.  The values
;; come from the headers of NVIDIA/open-gpu-kernel-modules, tag
;; 550.163.01 (MIT); each group names its header.  `make nv-abi-check'
;; compiles tools/nv-abi-check.c against those headers and compares every
;; entry of both tables.

;;; Code:

(defconst nelisp-gpu-nv-abi-version "550.163.01"
  "The only driver version these numbers are valid for.
NV_VERSION_STRING, src/common/inc/nvUnixVersion.h.")

(defconst nelisp-gpu-nv-abi-constants
  '(;; src/nvidia/arch/nvalloc/unix/include/nv-ioctl-numbers.h
    (NV_IOCTL_MAGIC . 70)
    (NV_ESC_CARD_INFO . 200)
    (NV_ESC_CHECK_VERSION_STR . 210)
    ;; src/nvidia/arch/nvalloc/unix/include/nv_escape.h
    (NV_ESC_RM_FREE . #x29)
    (NV_ESC_RM_CONTROL . #x2a)
    (NV_ESC_RM_ALLOC . #x2b)
    ;; src/nvidia/arch/nvalloc/unix/include/nv-ioctl.h
    (NV_RM_API_VERSION_CMD_QUERY . 50)
    ;; src/common/sdk/nvidia/inc/nvlimits.h
    (NV_MAX_DEVICES . 32)
    ;; src/common/sdk/nvidia/inc/class/cl0000.h, cl0080.h, cl2080.h
    (NV01_ROOT_CLIENT . #x41)
    (NV01_DEVICE_0 . #x80)
    (NV20_SUBDEVICE_0 . #x2080)
    ;; src/common/sdk/nvidia/inc/class/clc06f.h, clc0c0.h, clc1c0.h,
    ;; clc0b5.h, clc1b5.h
    (PASCAL_CHANNEL_GPFIFO_A . #xc06f)
    (PASCAL_COMPUTE_A . #xc0c0)
    (PASCAL_COMPUTE_B . #xc1c0)
    (PASCAL_DMA_COPY_A . #xc0b5)
    (PASCAL_DMA_COPY_B . #xc1b5)
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl0000/ctrl0000gpu.h
    (NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 . #x205)
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080gpu.h
    (NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 . #x800292)
    (NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE . 174)
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h
    (NV2080_CTRL_CMD_GPU_GET_NAME_STRING . #x20800110)
    (NV2080_CTRL_GPU_GET_NAME_STRING_FLAGS_TYPE_ASCII . 0)
    (NV2080_GPU_MAX_NAME_STRING_LENGTH . 64)
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080mc.h
    (NV2080_CTRL_CMD_MC_GET_ARCH_INFO . #x20801701)
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080fb.h
    (NV2080_CTRL_CMD_FB_GET_INFO_V2 . #x20801303)
    (NV2080_CTRL_FB_INFO_INDEX_BAR1_SIZE . 5)
    (NV2080_CTRL_FB_INFO_INDEX_TOTAL_RAM_SIZE . 8))
  "Alist of C names to numbers.")

(defconst nelisp-gpu-nv-abi-structs
  '(;; src/nvidia/arch/nvalloc/unix/include/nv-ioctl.h
    (nv_ioctl_rm_api_version_t 72
     (cmd 0 4) (reply 4 4) (versionString 8 64))
    (nv_ioctl_card_info_t 72
     (valid 0 1) (pci_info.domain 4 4) (pci_info.bus 8 1)
     (pci_info.slot 9 1) (pci_info.function 10 1) (pci_info.vendor_id 12 2)
     (pci_info.device_id 14 2) (gpu_id 16 4) (minor_number 56 4))
    ;; src/common/sdk/nvidia/inc/nvos.h
    (NVOS00_PARAMETERS 16
     (hRoot 0 4) (hObjectParent 4 4) (hObjectOld 8 4) (status 12 4))
    (NVOS21_PARAMETERS 32
     (hRoot 0 4) (hObjectParent 4 4) (hObjectNew 8 4) (hClass 12 4)
     (pAllocParms 16 8) (paramsSize 24 4) (status 28 4))
    (NVOS54_PARAMETERS 32
     (hClient 0 4) (hObject 4 4) (cmd 8 4) (flags 12 4) (params 16 8)
     (paramsSize 24 4) (status 28 4))
    ;; src/common/sdk/nvidia/inc/class/cl0080.h, cl2080.h
    (NV0080_ALLOC_PARAMETERS 56 (deviceId 0 4))
    (NV2080_ALLOC_PARAMETERS 4 (subDeviceId 0 4))
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl0000/ctrl0000gpu.h
    (NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS 32
     (gpuId 0 4) (deviceInstance 8 4) (subDeviceInstance 12 4))
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080gpu.h
    (NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS 700
     (numClasses 0 4) (classList 4 696))
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h
    (NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS 132
     (gpuNameStringFlags 0 4) (gpuNameString.ascii 4 64))
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080mc.h
    (NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS 16
     (architecture 0 4) (implementation 4 4))
    ;; src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080fb.h
    (NV2080_CTRL_FB_GET_INFO_V2_PARAMS 444
     (fbInfoListSize 0 4) (fbInfoList 4 440))
    (NV2080_CTRL_FB_INFO 8 (index 0 4) (data 4 4)))
  "List of (C-TYPE SIZE (FIELD OFFSET SIZE)...).")

(defun nelisp-gpu-nv-abi-const (name)
  "Return the number of the C constant NAME."
  (let ((cell (assq name nelisp-gpu-nv-abi-constants)))
    (unless cell
      (error "Unknown NVIDIA constant: %S" name))
    (cdr cell)))

(defun nelisp-gpu-nv-abi--struct (type)
  "Return the entry of the C structure TYPE."
  (or (assq type nelisp-gpu-nv-abi-structs)
      (error "Unknown NVIDIA structure: %S" type)))

(defun nelisp-gpu-nv-abi-size (type)
  "Return the size in bytes of the C structure TYPE."
  (nth 1 (nelisp-gpu-nv-abi--struct type)))

(defun nelisp-gpu-nv-abi-field (type field)
  "Return (OFFSET SIZE) of FIELD in the C structure TYPE."
  (let ((cell (assq field (cdr (cdr (nelisp-gpu-nv-abi--struct type))))))
    (unless cell
      (error "Unknown field of %S: %S" type field))
    (cdr cell)))

(provide 'nelisp-gpu-nv-abi)

;;; nelisp-gpu-nv-abi.el ends here
