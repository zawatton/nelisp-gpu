;;; nv-fake-kernel.el --- answers the query requests from data -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; Stands in for `nelisp-gpu-nv-kernel'.  A machine is a plist
;; (:version STRING :cards (CARD...)), a card a plist with :device-id :arch
;; :implementation :name :vram :bar1 :classes.  It enforces what the real
;; module does: a device needs the card node open, and an object with
;; children is not freed.

;;; Code:

(require 'nelisp-gpu-nv)

(defvar nv-fake--machine nil)
(defvar nv-fake--open nil "Alist of descriptors to paths.")
(defvar nv-fake--objects nil "Alist of handles to (PARENT CARD).")
(defvar nv-fake--next 0)

(defun nv-fake--open (path)
  (setq nv-fake--next (1+ nv-fake--next))
  (push (cons nv-fake--next path) nv-fake--open)
  nv-fake--next)

(defun nv-fake--close (fd)
  (setq nv-fake--open (delq (assq fd nv-fake--open) nv-fake--open))
  0)

(defun nv-fake--get (b type field &optional base)
  (nelisp-gpu-nv--get b type field base))

(defun nv-fake--set (b type field value &optional base)
  (nelisp-gpu-nv--set b type field value base))

(defun nv-fake--text (b type field text)
  (nelisp-os-buffer-copy-in b (car (nelisp-gpu-nv-abi-field type field)) text))

(defun nv-fake--cards (b)
  (let ((size (nelisp-gpu-nv-abi-size 'nv_ioctl_card_info_t))
        (type 'nv_ioctl_card_info_t)
        (i 0))
    (dolist (card (plist-get nv-fake--machine :cards))
      (let ((base (* i size)))
        ;; `valid' is one byte; the PCI ids are two.
        (nv-fake--set b type 'valid 1 base)
        (nv-fake--set b type 'pci_info.bus (1+ i) base)
        (nelisp-os-buffer-set-u16
         b (+ base (car (nelisp-gpu-nv-abi-field type 'pci_info.vendor_id)))
         #x10de)
        (nelisp-os-buffer-set-u16
         b (+ base (car (nelisp-gpu-nv-abi-field type 'pci_info.device_id)))
         (plist-get card :device-id))
        (nv-fake--set b type 'gpu_id (* 256 (1+ i)) base)
        (nv-fake--set b type 'minor_number i base))
      (setq i (1+ i)))
    0))

(defun nv-fake--alloc (b params)
  (let* ((type 'NVOS21_PARAMETERS)
         (class (nv-fake--get b type 'hClass))
         (parent (nv-fake--get b type 'hObjectParent))
         (object (nv-fake--get b type 'hObjectNew))
         (card nil)
         (status 0))
    (cond
     ((= class (nelisp-gpu-nv-abi-const 'NV01_ROOT_CLIENT))
      (setq nv-fake--next (1+ nv-fake--next))
      (setq object (+ #xc1000000 nv-fake--next))
      (nv-fake--set b type 'hObjectNew object))
     ((= class (nelisp-gpu-nv-abi-const 'NV01_DEVICE_0))
      (setq card (nv-fake--get params 'NV0080_ALLOC_PARAMETERS 'deviceId))
      (cond ((>= card (length (plist-get nv-fake--machine :cards)))
             (setq status #x1f))
            ((not (rassoc (format "/dev/nvidia%d" card) nv-fake--open))
             (setq status #x1b))))
     ((assq parent nv-fake--objects)
      (setq card (nth 2 (assq parent nv-fake--objects))))
     (t (setq status #x1f)))
    (when (= status 0)
      (push (list object parent card) nv-fake--objects))
    (nv-fake--set b type 'status status)
    0))

(defun nv-fake--free (b)
  (let* ((type 'NVOS00_PARAMETERS)
         (object (nv-fake--get b type 'hObjectOld))
         (entry (assq object nv-fake--objects))
         (children nil))
    (dolist (other nv-fake--objects)
      (when (and (not (eq other entry)) (= (nth 1 other) object))
        (setq children t)))
    (if (or (not entry) children)
        (nv-fake--set b type 'status #x1f)
      (setq nv-fake--objects (delq entry nv-fake--objects))
      (nv-fake--set b type 'status 0))
    0))

(defun nv-fake--control (b p)
  (let* ((type 'NVOS54_PARAMETERS)
         (command (nv-fake--get b type 'cmd))
         (entry (assq (nv-fake--get b type 'hObject) nv-fake--objects))
         (card (and entry (nth 2 entry)
                    (nth (nth 2 entry) (plist-get nv-fake--machine :cards))))
         (status 0))
    (unless (= (nv-fake--get b type 'paramsSize) (nelisp-os-buffer-size p))
      (error "fake: paramsSize differs from the buffer"))
    (cond
     ((= command (nelisp-gpu-nv-abi-const 'NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2))
      (let ((s 'NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS))
        (nv-fake--set p s 'deviceInstance
                      (1- (/ (nv-fake--get p s 'gpuId) 256)))))
     ((not card) (setq status #x56))
     ((= command (nelisp-gpu-nv-abi-const 'NV2080_CTRL_CMD_GPU_GET_NAME_STRING))
      (nv-fake--text p 'NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS
                     'gpuNameString.ascii (plist-get card :name)))
     ((= command (nelisp-gpu-nv-abi-const 'NV2080_CTRL_CMD_MC_GET_ARCH_INFO))
      (let ((s 'NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS))
        (nv-fake--set p s 'architecture (plist-get card :arch))
        (nv-fake--set p s 'implementation (plist-get card :implementation))))
     ((= command
         (nelisp-gpu-nv-abi-const 'NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2))
      (let* ((s 'NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS)
             (at (car (nelisp-gpu-nv-abi-field s 'classList))))
        (nv-fake--set p s 'numClasses (length (plist-get card :classes)))
        (dolist (class (plist-get card :classes))
          (nelisp-os-buffer-set-u32 p at class)
          (setq at (+ at 4)))))
     ((= command (nelisp-gpu-nv-abi-const 'NV2080_CTRL_CMD_FB_GET_INFO_V2))
      (let* ((s 'NV2080_CTRL_FB_GET_INFO_V2_PARAMS)
             (e 'NV2080_CTRL_FB_INFO)
             (base (car (nelisp-gpu-nv-abi-field s 'fbInfoList))))
        (dotimes (i (nv-fake--get p s 'fbInfoListSize))
          (let* ((at (+ base (* i (nelisp-gpu-nv-abi-size e))))
                 (index (nv-fake--get p e 'index at)))
            (nv-fake--set
             p e 'data
             (/ (plist-get card
                           (if (= index (nelisp-gpu-nv-abi-const
                                         'NV2080_CTRL_FB_INFO_INDEX_BAR1_SIZE))
                               :bar1
                             :vram))
                1024)
             at)))))
     (t (setq status #x56)))
    (nv-fake--set b type 'status status)
    0))

(defun nv-fake--ioctl (_fd request buffer referenced)
  (let ((nr (logand request #xff)))
    (unless (= (logand (ash request -16) #x3fff) (nelisp-os-buffer-size buffer))
      (error "fake: request size differs from the buffer"))
    (cond
     ((= nr (nelisp-gpu-nv-abi-const 'NV_ESC_CHECK_VERSION_STR))
      (nv-fake--text buffer 'nv_ioctl_rm_api_version_t 'versionString
                     (plist-get nv-fake--machine :version))
      0)
     ((= nr (nelisp-gpu-nv-abi-const 'NV_ESC_CARD_INFO))
      (nv-fake--cards buffer))
     ((= nr (nelisp-gpu-nv-abi-const 'NV_ESC_RM_ALLOC))
      (nv-fake--alloc buffer referenced))
     ((= nr (nelisp-gpu-nv-abi-const 'NV_ESC_RM_FREE))
      (nv-fake--free buffer))
     ((= nr (nelisp-gpu-nv-abi-const 'NV_ESC_RM_CONTROL))
      (nv-fake--control buffer referenced))
     (t -22))))

(defmacro nv-fake-with-machine (machine &rest body)
  "Run BODY with the kernel replaced by the fake MACHINE."
  (declare (indent 1))
  `(let ((nv-fake--machine ,machine)
         (nv-fake--open nil)
         (nv-fake--objects nil)
         (nv-fake--next 100)
         (nelisp-gpu-nv-kernel (list :open #'nv-fake--open
                                     :close #'nv-fake--close
                                     :ioctl #'nv-fake--ioctl)))
     ,@body))

(defun nv-fake-clean-p ()
  "Return non-nil if every descriptor and object was released."
  (and (null nv-fake--open) (null nv-fake--objects)
       (= nelisp-gpu-nv-live-objects 0)))

(provide 'nv-fake-kernel)

;;; nv-fake-kernel.el ends here
