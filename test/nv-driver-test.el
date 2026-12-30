;;; nv-driver-test.el --- tests of the NVIDIA driver on NeLisp -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; Needs an NVIDIA card with the supported driver and nvidia-smi.  Every
;; request is read only.  Run with `make nv-test'.  With
;; NELISP_NV_OPEN_CARD=0 the tests that need a device are skipped.

;;; Code:

(load (expand-file-name "../tools/nv-load.el"
                        (file-name-directory load-file-name))
      nil t)
(add-to-list 'load-path (file-name-directory load-file-name))
(require 'nelisp-gpu-driver)
(require 'nelisp-gpu-nv)
(require 'nv-test-lib)

(setq nelisp-gpu-nv-open-card-device
      (not (equal (getenv "NELISP_NV_OPEN_CARD") "0")))
;; Class numbers are read outside of a session too.
(setq nelisp-gpu-nv-abi-current
      (nelisp-gpu-nv-check-version (nelisp-gpu-nv-driver-version)))

(defmacro nv-test-device (name &rest body)
  "Like `nv-test', for a test that needs a device."
  (declare (indent 1))
  `(if nelisp-gpu-nv-open-card-device
       (nv-test ,name ,@body)
     (setq nv-test--skipped (1+ nv-test--skipped))
     (princ (format "SKIP %s (card node not opened)\n" ,name))))

(defun nv-test--session (function)
  "Call FUNCTION with the deepest session this run may open."
  (if nelisp-gpu-nv-open-card-device
      (nelisp-gpu-nv-call-with-session function)
    (nelisp-gpu-nv-call-with-client-session function)))

(defmacro nv-test (name &rest body)
  "Run BODY as the test NAME; it passes if BODY returns non-nil."
  (declare (indent 1))
  `(let ((outcome (condition-case err (progn ,@body)
                    (error (princ (format "  error %S\n" err)) nil))))
     (if outcome
         (setq nv-test--passed (1+ nv-test--passed))
       (setq nv-test--failed (1+ nv-test--failed)))
     (princ (format "%s %s\n" (if outcome "PASS" "FAIL") ,name))))

(defun nv-test--fd-count ()
  "Return the number of entries of /proc/self/fd."
  (length (directory-files "/proc/self/fd")))

(defun nv-test--smi (&rest arguments)
  "Return the output of nvidia-smi with ARGUMENTS."
  (with-temp-buffer
    (unless (eql 0 (apply #'call-process "nvidia-smi" nil t nil arguments))
      (error "nvidia-smi failed"))
    (buffer-string)))

(defvar nv-test--info
  (and nelisp-gpu-nv-open-card-device (nelisp-gpu-nv-query)))

(let* ((row (split-string
             (car (split-string
                   (nv-test--smi
                    "--query-gpu=driver_version,name,pci.bus_id,pci.device_id,memory.total"
                    "--format=csv,noheader,nounits")
                   "\n" t))
             ", " t))
       (session (nelisp-gpu-nv-call-with-client-session #'identity))
       (card (plist-get session :card))
       (bar1 (nv-test--smi "-q" "-i" "0" "-d" "MEMORY")))
  (nv-test "driver version equals nvidia-smi"
    (equal (plist-get session :version) (nth 0 row)))
  (nv-test "PCI bus id equals nvidia-smi"
    (equal (nelisp-gpu-nv-bus-id card) (nth 2 row)))
  (nv-test "PCI vendor and device ids equal nvidia-smi"
    (equal (format "0x%04X%04X"
                   (plist-get card :device-id) (plist-get card :vendor-id))
           (nth 3 row)))
  (nv-test-device "name equals nvidia-smi"
    (equal (plist-get nv-test--info :name) (nth 1 row)))
  (nv-test-device "video memory size equals nvidia-smi"
    (= (/ (plist-get nv-test--info :vram-bytes) 1048576)
       (string-to-number (nth 4 row))))
  (nv-test-device "BAR1 size equals nvidia-smi"
    (and (string-match "BAR1 Memory Usage[^\n]*\n +Total +: \\([0-9]+\\) MiB"
                       bar1)
         (= (/ (plist-get nv-test--info :bar1-bytes) 1048576)
            (string-to-number (match-string 1 bar1))))))

(nv-test-device "architecture is GP10x"
  (= (plist-get nv-test--info :architecture) #x130))

(dolist (name '(PASCAL_COMPUTE_B PASCAL_CHANNEL_GPFIFO_A))
  (nv-test-device (format "class list contains %s" name)
    (memq (nelisp-gpu-nv-abi-const name)
          (plist-get nv-test--info :classes))))

(nv-test "an unknown version is refused by the check"
  (condition-case nil
      (progn (nelisp-gpu-nv-check-version "999.99.99") nil)
    (nelisp-gpu-nv-unsupported-version t)))

(nv-test "an unknown version stops the session before any other request"
  (let ((read (symbol-function 'nelisp-gpu-nv--read-version))
        (ioctl (symbol-function 'nelisp-gpu-nv--ioctl))
        (before (nv-test--fd-count))
        (requests 0))
    (unwind-protect
        (progn
          (fset 'nelisp-gpu-nv--read-version (lambda (_fd) "999.99.99"))
          (fset 'nelisp-gpu-nv--ioctl
                (lambda (&rest _) (setq requests (1+ requests)) 0))
          (and (condition-case nil
                   (progn (nelisp-gpu-nv-call-with-session #'ignore) nil)
                 (nelisp-gpu-nv-unsupported-version t))
               (= requests 0)
               (= (nv-test--fd-count) before)))
      (fset 'nelisp-gpu-nv--read-version read)
      (fset 'nelisp-gpu-nv--ioctl ioctl))))

(nv-test "50 open and close rounds keep the descriptor count"
  (let ((before (nv-test--fd-count))
        (rounds 0))
    (dotimes (_ 50)
      (nv-test--session (lambda (_session) (setq rounds (1+ rounds)))))
    (and (= rounds 50)
         (= (nv-test--fd-count) before)
         (= nelisp-gpu-nv-live-objects 0))))

(nv-test "an invalid control reports its RM status and frees everything"
  (let ((before (nv-test--fd-count))
        (status nil)
        (inside nil))
    (condition-case err
        (nv-test--session
         (lambda (session)
           (setq inside nelisp-gpu-nv-live-objects)
           (let ((subdevice (plist-get session :subdevice)))
             (nelisp-os-with-buffer (p 4)
               (nelisp-gpu-nv--control
                (plist-get session :fd) (plist-get session :client)
                (or subdevice (plist-get session :client))
                (if subdevice #x2080ffff #xffff) p)))))
      (nelisp-gpu-nv-rm-error
       (setq status (plist-get (cdr (cdr err)) :status))
       (princ (format "  %S\n" err))))
    (and (integerp status) (/= status 0)
         (eql inside (if nelisp-gpu-nv-open-card-device 3 1))
         (= nelisp-gpu-nv-live-objects 0)
         (= (nv-test--fd-count) before))))

(nv-test "a failed device allocation frees the client"
  (let ((real (symbol-function 'nelisp-gpu-nv--device-instance))
        (before (nv-test--fd-count)))
    (unwind-protect
        (progn
          ;; With the card node held, ask for a device that does not exist;
          ;; without it the driver refuses any device.
          (when nelisp-gpu-nv-open-card-device
            (fset 'nelisp-gpu-nv--device-instance (lambda (&rest _) 31)))
          (and (condition-case err
                   (progn (nelisp-gpu-nv-call-with-session #'ignore) nil)
                 (nelisp-gpu-nv-rm-error (princ (format "  %S\n" err)) t))
               (= nelisp-gpu-nv-live-objects 0)
               (= (nv-test--fd-count) before)))
      (fset 'nelisp-gpu-nv--device-instance real))))

(defun nv-test--card-of (driver)
  "Return the description of card 0 of DRIVER."
  (nelisp-gpu-driver-query 0 driver))

(nv-test "vulkan probe and query describe the card"
  (let ((info (nv-test--card-of 'vulkan)))
    (and (= (length (nelisp-gpu-driver-probe 'vulkan)) 1)
         (eq (plist-get info :status) 'verified)
         (eql (plist-get info :vendor-id) #x10de)
         (eql (plist-get info :device-id) #x1c03))))

(nv-test "nv probe lists the card and is not chosen to run work"
  (and (= (length (nelisp-gpu-driver-probe 'nv)) 1)
       (eq (nelisp-gpu-driver-select) 'vulkan)))

(nv-test-device "nv query names the family of the real card"
  (let ((info (nv-test--card-of 'nv)))
    (and (eq (plist-get info :family) 'pascal)
         (eql (plist-get info :compute) #xc1c0)
         (null (plist-get info :missing))
         (eq (plist-get info :status) 'query-only)
         (equal (plist-get info :name)
                (plist-get (nv-test--card-of 'vulkan) :name))
         (= nelisp-gpu-nv-live-objects 0))))

(nv-test-summary)

;;; nv-driver-test.el ends here
