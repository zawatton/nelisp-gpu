;;; nelisp-gpu-nv-families.el --- NVIDIA GPU families, data only -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Commentary:

;; One entry per family.  A card is matched by its architecture number and
;; by the classes it lists, never by its model name.
;;
;;   :name            family
;;   :architectures   NV2080 MC architecture numbers
;;   :compute         (CLASS . LAUNCH-DESCRIPTOR-LAYOUT), best first
;;   :gpfifo :copy    class numbers, best first
;;   :announce        how new work is made known: `gpput' or `doorbell'
;;   :announce-confirmed  non-nil once our own submission worked
;;   :features        :dot8 (native 8-bit dot), :fp16, :coopmat;
;;                    t, `no', or nil for unknown or chip dependent
;;   :status          `query-verified' (queries ran on real hardware) or
;;                    `generated' (from the sources only)
;;
;; Sources.  OGKM is NVIDIA/open-gpu-kernel-modules 550.163.01, DOC is
;; NVIDIA/open-gpu-doc at 9fdf5c4, MESA is Mesa 26.3.3 (MIT),
;; src/nouveau.  Facts and numbers only; no code was copied.
;;   architectures: OGKM src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080mc.h
;;   class numbers: OGKM src/common/sdk/nvidia/inc/class/cl*.h
;;   classes per chip: OGKM src/nvidia/generated/g_gpu_class_list.c (TU102,
;;     TU116, GA100, GA102, AD102); Pascal is not in that module, its
;;     classes were read from a GP106
;;   layouts (QMD version per compute class): MESA compiler/nak/qmd.rs,
;;     nak_fill_qmd; the field definitions are in DOC classes/compute
;;   announce: OGKM kernel-open/nvidia-uvm/uvm_maxwell_host.c (GPPut only)
;;     and uvm_volta_host.c (GPPut, then the doorbell).  That is the kernel
;;     module's own submission; from user space nothing is confirmed.  MESA
;;     does not settle it: NVK hands its command stream to the nouveau
;;     kernel module (DRM_NOUVEAU_EXEC), which does the announcing.
;;   features of Turing, Ampere, Ada: MESA vulkan/nvk_physical_device.c
;;     (accelerated 4x8 dot from Volta, fp16 from shader model 7.0,
;;     cooperative matrix from Turing except TU11x)

;;; Code:

(defconst nelisp-gpu-nv-families
  '((:name pascal
     :architectures (#x130)
     :compute ((#xc1c0 . "clc0c0qmd V2_1") (#xc0c0 . "clc0c0qmd V2_1"))
     :gpfifo (#xc06f)
     :copy (#xc1b5 #xc0b5)
     :announce gpput
     :announce-confirmed nil
     ;; GP106, proprietary driver 550.163.01, vulkaninfo: the signed packed
     ;; 4x8 bit dot product is reported accelerated (NVK reports it from
     ;; Volta only), shaderFloat16 is false and no cooperative matrix
     ;; extension is listed.  GP100 was not examined.
     :features (:dot8 t :fp16 no :coopmat no)
     :status query-verified)
    (:name turing
     :architectures (#x160)
     :compute ((#xc5c0 . "clc3c0qmd V2_2"))
     :gpfifo (#xc46f)
     :copy (#xc5b5)
     :announce doorbell
     :announce-confirmed nil
     :features (:dot8 t :fp16 t :coopmat nil)
     :status generated)
    (:name ampere
     :architectures (#x170)
     :compute ((#xc7c0 . "clc6c0qmd V3_0") (#xc6c0 . "clc6c0qmd V3_0"))
     :gpfifo (#xc56f)
     :copy (#xc7b5 #xc6b5)
     :announce doorbell
     :announce-confirmed nil
     :features (:dot8 t :fp16 t :coopmat t)
     :status generated)
    (:name ada
     :architectures (#x190)
     :compute ((#xc9c0 . "clc6c0qmd V3_0"))
     :gpfifo (#xc56f)
     :copy (#xc7b5)
     :announce doorbell
     :announce-confirmed nil
     :features (:dot8 t :fp16 t :coopmat t)
     :status generated)))

(provide 'nelisp-gpu-nv-families)

;;; nelisp-gpu-nv-families.el ends here
