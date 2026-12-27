;;; nelisp-gpu-nv.el --- user-space NVIDIA driver, read-only queries -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Commentary:

;; Talks to NVIDIA's stock kernel module through ioctl(2) on
;; /dev/nvidiactl.  This step only reads: it allocates one RM client, a
;; device and a subdevice, runs GET controls and frees everything.  It
;; creates no channel, maps no memory and submits no GPU work.
;;
;; The kernel module allocates a device only for a process that holds the
;; card's node, /dev/nvidiaN, open (nv_is_gpu_accessible in
;; kernel-open/nvidia/nv.c); otherwise the RM status is #x1b.  Opening that
;; node is off by default, see `nelisp-gpu-nv-open-card-device'.
;;
;; NeLisp on Linux x86-64 only.  `nelisp-os-ioctl' (NeLisp's nl-ffi
;; package) must be on `load-path'.  The numbers in `nelisp-gpu-nv-abi'
;; are valid for one driver version; any other version is refused.
;;
;; A buffer smaller than the size encoded in an ioctl request lets the
;; kernel write past it, so every request number is computed from the size
;; of the buffer that is passed with it.

;;; Code:

(require 'nelisp-os-ioctl)
(require 'nelisp-gpu-nv-abi)

(declare-function syscall-direct "ext:nelisp" (nr a b c d e f))

(define-error 'nelisp-gpu-nv-error "NVIDIA driver error")
(define-error 'nelisp-gpu-nv-os-error "NVIDIA system call failed"
  'nelisp-gpu-nv-error)
(define-error 'nelisp-gpu-nv-unsupported-version
  "Unsupported NVIDIA driver version" 'nelisp-gpu-nv-error)
(define-error 'nelisp-gpu-nv-rm-error "NVIDIA RM status is not 0"
  'nelisp-gpu-nv-error)

(defconst nelisp-gpu-nv-control-device "/dev/nvidiactl")

(defvar nelisp-gpu-nv-open-card-device nil
  "Non-nil means hold /dev/nvidiaN open around the device allocation.
N is the minor number from the card list.  Without it the driver refuses
the device, so name, classes and memory sizes cannot be read.")

;; Handles are chosen by the client and are local to it.
(defconst nelisp-gpu-nv--device-handle #xcf000080)
(defconst nelisp-gpu-nv--subdevice-handle #xcf002080)

(defvar nelisp-gpu-nv-live-objects 0
  "Number of RM objects allocated and not yet freed by this process.")

;;; Buffers and fields

(defmacro nelisp-gpu-nv--with-struct (spec &rest body)
  "Run BODY with a zeroed buffer as large as a C structure.
SPEC is (VAR TYPE)."
  (declare (indent 1))
  `(nelisp-os-with-buffer (,(car spec) (nelisp-gpu-nv-abi-size ,(cadr spec)))
     ,@body))

(defun nelisp-gpu-nv--get (buffer type field &optional base)
  "Return the number in FIELD of the structure TYPE at BASE in BUFFER."
  (let* ((place (nelisp-gpu-nv-abi-field type field))
         (offset (+ (or base 0) (car place)))
         (size (cadr place)))
    (cond ((= size 1) (nelisp-os-buffer-get-u8 buffer offset))
          ((= size 2) (nelisp-os-buffer-get-u16 buffer offset))
          ((= size 4) (nelisp-os-buffer-get-u32 buffer offset))
          ((= size 8) (nelisp-os-buffer-get-u64 buffer offset))
          (t (error "Field %S of %S is not a number" field type)))))

(defun nelisp-gpu-nv--set (buffer type field value &optional base)
  "Store VALUE in FIELD of the structure TYPE at BASE in BUFFER."
  (let* ((place (nelisp-gpu-nv-abi-field type field))
         (offset (+ (or base 0) (car place)))
         (size (cadr place)))
    (cond ((= size 1) (nelisp-os-buffer-set-u8 buffer offset value))
          ((= size 4) (nelisp-os-buffer-set-u32 buffer offset value))
          ((= size 8) (nelisp-os-buffer-set-u64 buffer offset value))
          (t (error "Field %S of %S cannot be set" field type)))))

(defun nelisp-gpu-nv--string (buffer type field)
  "Return the NUL terminated string in FIELD of TYPE in BUFFER."
  (let* ((place (nelisp-gpu-nv-abi-field type field))
         (bytes (nelisp-os-buffer-copy-out buffer (car place) (cadr place)))
         (end 0))
    (while (and (< end (length bytes)) (/= 0 (aref bytes end)))
      (setq end (1+ end)))
    (substring bytes 0 end)))

;;; System calls

(defun nelisp-gpu-nv--open (path)
  "Open PATH read/write and close-on-exec and return the descriptor."
  (nelisp-os-with-buffer (name (1+ (length path)))
    (nelisp-os-buffer-copy-in name 0 path)
    ;; open(2), O_RDWR | O_CLOEXEC
    (let ((fd (syscall-direct 2 (nelisp-os-buffer-address name)
                              #o2000002 0 0 0 0)))
      (when (< fd 0)
        (signal 'nelisp-gpu-nv-os-error (list 'open path (- fd))))
      fd)))

(defun nelisp-gpu-nv--close (fd)
  "Close the descriptor FD."
  (syscall-direct 3 fd 0 0 0 0 0))

(defun nelisp-gpu-nv--request (nr size)
  "Return the _IOWR request number for NR with a SIZE byte argument."
  (unless (and (> size 0) (< size (ash 1 14)))
    (error "ioctl argument size out of range: %d" size))
  (logior (ash 3 30) (ash size 16)
          (ash (nelisp-gpu-nv-abi-const 'NV_IOCTL_MAGIC) 8)
          nr))

(defun nelisp-gpu-nv--ioctl (fd escape buffer)
  "Call the NVIDIA ESCAPE (a C name) on FD with BUFFER."
  (let ((result (nelisp-os-ioctl
                 fd
                 (nelisp-gpu-nv--request (nelisp-gpu-nv-abi-const escape)
                                         (nelisp-os-buffer-size buffer))
                 buffer)))
    (when (< result 0)
      (signal 'nelisp-gpu-nv-os-error (list escape (- result))))
    result))

;;; Version and cards

(defun nelisp-gpu-nv-check-version (version)
  "Return VERSION, or signal if it is not the one the ABI was taken from."
  (unless (equal version nelisp-gpu-nv-abi-version)
    (signal 'nelisp-gpu-nv-unsupported-version
            (list version 'supported nelisp-gpu-nv-abi-version)))
  version)

(defun nelisp-gpu-nv--read-version (fd)
  "Return the driver version string reported on FD."
  (nelisp-gpu-nv--with-struct (b 'nv_ioctl_rm_api_version_t)
    (nelisp-gpu-nv--set b 'nv_ioctl_rm_api_version_t 'cmd
                        (nelisp-gpu-nv-abi-const 'NV_RM_API_VERSION_CMD_QUERY))
    (nelisp-gpu-nv--ioctl fd 'NV_ESC_CHECK_VERSION_STR b)
    (nelisp-gpu-nv--string b 'nv_ioctl_rm_api_version_t 'versionString)))

(defun nelisp-gpu-nv--cards (fd)
  "Return the cards listed on FD, each a plist."
  (let ((size (nelisp-gpu-nv-abi-size 'nv_ioctl_card_info_t))
        (count (nelisp-gpu-nv-abi-const 'NV_MAX_DEVICES))
        (cards nil))
    (nelisp-os-with-buffer (b (* count size))
      (nelisp-gpu-nv--ioctl fd 'NV_ESC_CARD_INFO b)
      (dotimes (i count)
        (let ((base (* i size)))
          (unless (= 0 (nelisp-gpu-nv--get b 'nv_ioctl_card_info_t 'valid base))
            (let ((card nil))
              (dolist (pair '((:domain . pci_info.domain)
                              (:bus . pci_info.bus)
                              (:slot . pci_info.slot)
                              (:function . pci_info.function)
                              (:vendor-id . pci_info.vendor_id)
                              (:device-id . pci_info.device_id)
                              (:gpu-id . gpu_id)
                              (:minor . minor_number)))
                (setq card (plist-put card (car pair)
                                      (nelisp-gpu-nv--get
                                       b 'nv_ioctl_card_info_t (cdr pair) base))))
              (push card cards))))))
    (nreverse cards)))

;;; RM objects

(defun nelisp-gpu-nv--check-status (buffer type what)
  "Signal if the RM status of the structure TYPE in BUFFER is not 0.
WHAT describes the operation."
  (let ((status (nelisp-gpu-nv--get buffer type 'status)))
    (unless (= status 0)
      (signal 'nelisp-gpu-nv-rm-error (list what :status status)))))

(defun nelisp-gpu-nv--alloc (fd root parent object class params)
  "Allocate an RM object of CLASS (a C name) and return its handle.
ROOT, PARENT and OBJECT are handles; all 0 for a new client.  PARAMS is
the buffer of allocation parameters, or nil."
  (nelisp-gpu-nv--with-struct (b 'NVOS21_PARAMETERS)
    (nelisp-gpu-nv--set b 'NVOS21_PARAMETERS 'hRoot root)
    (nelisp-gpu-nv--set b 'NVOS21_PARAMETERS 'hObjectParent parent)
    (nelisp-gpu-nv--set b 'NVOS21_PARAMETERS 'hObjectNew object)
    (nelisp-gpu-nv--set b 'NVOS21_PARAMETERS 'hClass
                        (nelisp-gpu-nv-abi-const class))
    (when params
      (nelisp-os-buffer-set-pointer
       b (car (nelisp-gpu-nv-abi-field 'NVOS21_PARAMETERS 'pAllocParms))
       params)
      (nelisp-gpu-nv--set b 'NVOS21_PARAMETERS 'paramsSize
                          (nelisp-os-buffer-size params)))
    (nelisp-gpu-nv--ioctl fd 'NV_ESC_RM_ALLOC b)
    (nelisp-gpu-nv--check-status b 'NVOS21_PARAMETERS (list 'alloc class))
    (setq nelisp-gpu-nv-live-objects (1+ nelisp-gpu-nv-live-objects))
    (nelisp-gpu-nv--get b 'NVOS21_PARAMETERS 'hObjectNew)))

(defun nelisp-gpu-nv--free (fd root parent object)
  "Free the RM OBJECT below PARENT of the client ROOT."
  (nelisp-gpu-nv--with-struct (b 'NVOS00_PARAMETERS)
    (nelisp-gpu-nv--set b 'NVOS00_PARAMETERS 'hRoot root)
    (nelisp-gpu-nv--set b 'NVOS00_PARAMETERS 'hObjectParent parent)
    (nelisp-gpu-nv--set b 'NVOS00_PARAMETERS 'hObjectOld object)
    (nelisp-gpu-nv--ioctl fd 'NV_ESC_RM_FREE b)
    (nelisp-gpu-nv--check-status b 'NVOS00_PARAMETERS (list 'free object))
    (setq nelisp-gpu-nv-live-objects (1- nelisp-gpu-nv-live-objects))))

(defun nelisp-gpu-nv--control (fd client object command params)
  "Run the RM control COMMAND on OBJECT of CLIENT.
COMMAND is a C name or a number.  PARAMS is the parameter buffer, which
the driver reads and writes."
  (nelisp-gpu-nv--with-struct (b 'NVOS54_PARAMETERS)
    (nelisp-gpu-nv--set b 'NVOS54_PARAMETERS 'hClient client)
    (nelisp-gpu-nv--set b 'NVOS54_PARAMETERS 'hObject object)
    (nelisp-gpu-nv--set b 'NVOS54_PARAMETERS 'cmd
                        (if (symbolp command)
                            (nelisp-gpu-nv-abi-const command)
                          command))
    (nelisp-os-buffer-set-pointer
     b (car (nelisp-gpu-nv-abi-field 'NVOS54_PARAMETERS 'params)) params)
    (nelisp-gpu-nv--set b 'NVOS54_PARAMETERS 'paramsSize
                        (nelisp-os-buffer-size params))
    (nelisp-gpu-nv--ioctl fd 'NV_ESC_RM_CONTROL b)
    (nelisp-gpu-nv--check-status b 'NVOS54_PARAMETERS
                                 (list 'control command))))

;;; Session

(defun nelisp-gpu-nv--device-instance (fd client gpu-id)
  "Return the device instance of the card with GPU-ID."
  (let ((type 'NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS))
    (nelisp-gpu-nv--with-struct (p type)
      (nelisp-gpu-nv--set p type 'gpuId gpu-id)
      (nelisp-gpu-nv--control fd client client
                              'NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 p)
      (nelisp-gpu-nv--get p type 'deviceInstance))))

(defun nelisp-gpu-nv--call-with-client (fd function)
  "Call FUNCTION with a new client handle and free the client."
  (let ((client (nelisp-gpu-nv--alloc fd 0 0 0 'NV01_ROOT_CLIENT nil)))
    (unwind-protect
        (funcall function client)
      (nelisp-gpu-nv--free fd client 0 client))))

(defun nelisp-gpu-nv--call-with-device (fd client instance function)
  "Call FUNCTION with a device and a subdevice of CLIENT, then free them.
INSTANCE is the device instance."
  (let ((device nelisp-gpu-nv--device-handle)
        (subdevice nelisp-gpu-nv--subdevice-handle))
    (nelisp-gpu-nv--with-struct (p 'NV0080_ALLOC_PARAMETERS)
      (nelisp-gpu-nv--set p 'NV0080_ALLOC_PARAMETERS 'deviceId instance)
      (nelisp-gpu-nv--alloc fd client client device 'NV01_DEVICE_0 p))
    (unwind-protect
        (progn
          (nelisp-gpu-nv--with-struct (p 'NV2080_ALLOC_PARAMETERS)
            (nelisp-gpu-nv--alloc fd client device subdevice
                                  'NV20_SUBDEVICE_0 p))
          (unwind-protect
              (funcall function device subdevice)
            (nelisp-gpu-nv--free fd client device subdevice)))
      (nelisp-gpu-nv--free fd client client device))))

(defun nelisp-gpu-nv-call-with-client-session (function &optional index)
  "Open the control device, call FUNCTION with a session and close.
The session is a plist with :fd, :version, :cards, :card and :client.
INDEX selects the card, 0 by default.  The client is freed and the
descriptor closed on every exit."
  (let ((fd (nelisp-gpu-nv--open nelisp-gpu-nv-control-device)))
    (unwind-protect
        (let* ((version (nelisp-gpu-nv-check-version
                         (nelisp-gpu-nv--read-version fd)))
               (cards (nelisp-gpu-nv--cards fd))
               (card (nth (or index 0) cards)))
          (unless card
            (signal 'nelisp-gpu-nv-error (list 'no-card (or index 0))))
          (nelisp-gpu-nv--call-with-client
           fd
           (lambda (client)
             (funcall function
                      (list :fd fd :version version :cards cards
                            :card card :client client)))))
      (nelisp-gpu-nv--close fd))))

(defun nelisp-gpu-nv--call-with-card-device (card function)
  "Call FUNCTION, holding the node of CARD open if that is enabled."
  (if (not nelisp-gpu-nv-open-card-device)
      (funcall function)
    (let ((fd (nelisp-gpu-nv--open
               (format "/dev/nvidia%d" (plist-get card :minor)))))
      (unwind-protect
          (funcall function)
        (nelisp-gpu-nv--close fd)))))

(defun nelisp-gpu-nv-call-with-session (function &optional index)
  "Call FUNCTION with a session that also has a device and a subdevice.
It is the session of `nelisp-gpu-nv-call-with-client-session' with
:device and :subdevice added.  Objects are freed in reverse order on
every exit."
  (nelisp-gpu-nv-call-with-client-session
   (lambda (session)
     (let ((fd (plist-get session :fd))
           (client (plist-get session :client))
           (card (plist-get session :card)))
       (nelisp-gpu-nv--call-with-card-device
        card
        (lambda ()
          (nelisp-gpu-nv--call-with-device
           fd client
           (nelisp-gpu-nv--device-instance fd client (plist-get card :gpu-id))
           (lambda (device subdevice)
             (funcall function
                      (append session (list :device device
                                            :subdevice subdevice)))))))))
   index))

;;; Queries

(defun nelisp-gpu-nv-name (session)
  "Return the name string of the card of SESSION."
  (let ((type 'NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS))
    (nelisp-gpu-nv--with-struct (p type)
      (nelisp-gpu-nv--set
       p type 'gpuNameStringFlags
       (nelisp-gpu-nv-abi-const
        'NV2080_CTRL_GPU_GET_NAME_STRING_FLAGS_TYPE_ASCII))
      (nelisp-gpu-nv--control (plist-get session :fd)
                              (plist-get session :client)
                              (plist-get session :subdevice)
                              'NV2080_CTRL_CMD_GPU_GET_NAME_STRING p)
      (nelisp-gpu-nv--string p type 'gpuNameString.ascii))))

(defun nelisp-gpu-nv-arch (session)
  "Return (ARCHITECTURE . IMPLEMENTATION) of the card of SESSION."
  (let ((type 'NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS))
    (nelisp-gpu-nv--with-struct (p type)
      (nelisp-gpu-nv--control (plist-get session :fd)
                              (plist-get session :client)
                              (plist-get session :subdevice)
                              'NV2080_CTRL_CMD_MC_GET_ARCH_INFO p)
      (cons (nelisp-gpu-nv--get p type 'architecture)
            (nelisp-gpu-nv--get p type 'implementation)))))

(defun nelisp-gpu-nv-classes (session)
  "Return the class numbers the device of SESSION supports."
  (let ((type 'NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS))
    (nelisp-gpu-nv--with-struct (p type)
      (nelisp-gpu-nv--control (plist-get session :fd)
                              (plist-get session :client)
                              (plist-get session :device)
                              'NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 p)
      (let ((count (nelisp-gpu-nv--get p type 'numClasses))
            (base (car (nelisp-gpu-nv-abi-field type 'classList)))
            (classes nil))
        (unless (<= count (nelisp-gpu-nv-abi-const
                           'NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE))
          (signal 'nelisp-gpu-nv-error (list 'class-count count)))
        (dotimes (i count)
          (push (nelisp-os-buffer-get-u32 p (+ base (* 4 i))) classes))
        (sort classes #'<)))))

(defun nelisp-gpu-nv-memory (session)
  "Return (VRAM-BYTES . BAR1-BYTES) of the card of SESSION."
  (let* ((type 'NV2080_CTRL_FB_GET_INFO_V2_PARAMS)
         (entry 'NV2080_CTRL_FB_INFO)
         (indexes (list (nelisp-gpu-nv-abi-const
                         'NV2080_CTRL_FB_INFO_INDEX_TOTAL_RAM_SIZE)
                        (nelisp-gpu-nv-abi-const
                         'NV2080_CTRL_FB_INFO_INDEX_BAR1_SIZE)))
         (base (car (nelisp-gpu-nv-abi-field type 'fbInfoList)))
         (step (nelisp-gpu-nv-abi-size entry)))
    (nelisp-gpu-nv--with-struct (p type)
      (nelisp-gpu-nv--set p type 'fbInfoListSize (length indexes))
      (let ((i 0))
        (dolist (index indexes)
          (nelisp-gpu-nv--set p entry 'index index (+ base (* i step)))
          (setq i (1+ i))))
      (nelisp-gpu-nv--control (plist-get session :fd)
                              (plist-get session :client)
                              (plist-get session :subdevice)
                              'NV2080_CTRL_CMD_FB_GET_INFO_V2 p)
      ;; The driver reports both sizes in KiB.
      (cons (* 1024 (nelisp-gpu-nv--get p entry 'data base))
            (* 1024 (nelisp-gpu-nv--get p entry 'data (+ base step)))))))

(defun nelisp-gpu-nv-query (&optional index)
  "Return a plist describing card INDEX, 0 by default."
  (nelisp-gpu-nv-call-with-session
   (lambda (session)
     (let ((arch (nelisp-gpu-nv-arch session))
           (memory (nelisp-gpu-nv-memory session)))
       (list :version (plist-get session :version)
             :card (plist-get session :card)
             :card-count (length (plist-get session :cards))
             :name (nelisp-gpu-nv-name session)
             :architecture (car arch)
             :implementation (cdr arch)
             :classes (nelisp-gpu-nv-classes session)
             :vram-bytes (car memory)
             :bar1-bytes (cdr memory))))
   index))

(defun nelisp-gpu-nv-bus-id (card)
  "Return the PCI bus id of CARD in the form nvidia-smi prints."
  (format "%08X:%02X:%02X.%X"
          (plist-get card :domain) (plist-get card :bus)
          (plist-get card :slot) (plist-get card :function)))

(defun nelisp-gpu-nv-print-info (&optional index)
  "Print the description of card INDEX, 0 by default.
What needs a device is left out unless `nelisp-gpu-nv-open-card-device'."
  (nelisp-gpu-nv-call-with-client-session
   (lambda (session)
     (let ((card (plist-get session :card)))
       (princ (format "driver version  %s\n" (plist-get session :version)))
       (princ (format "cards           %d\n"
                      (length (plist-get session :cards))))
       (princ (format "pci             %s vendor %04x device %04x\n"
                      (nelisp-gpu-nv-bus-id card)
                      (plist-get card :vendor-id)
                      (plist-get card :device-id)))))
   index)
  (if (not nelisp-gpu-nv-open-card-device)
      (princ "name, classes and memory: not read (card node not opened)\n")
    (let ((info (nelisp-gpu-nv-query index)))
      (princ (format "name            %s\n" (plist-get info :name)))
      (princ (format "architecture    #x%x implementation %d\n"
                     (plist-get info :architecture)
                     (plist-get info :implementation)))
      (princ (format "video memory    %d MiB\n"
                     (/ (plist-get info :vram-bytes) 1048576)))
      (princ (format "BAR1            %d MiB\n"
                     (/ (plist-get info :bar1-bytes) 1048576)))
      (princ (format "classes (%d)     %s\n"
                     (length (plist-get info :classes))
                     (mapconcat (lambda (c) (format "%04x" c))
                                (plist-get info :classes) " ")))))
  nil)

(provide 'nelisp-gpu-nv)

;;; nelisp-gpu-nv.el ends here
