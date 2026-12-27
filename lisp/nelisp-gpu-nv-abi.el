;;; nelisp-gpu-nv-abi.el --- NVIDIA kernel interface per driver version -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Commentary:

;; Request numbers, control numbers, structure sizes and field offsets of
;; the driver change between versions.  Each version has one data file,
;; lisp/nv-abi/VERSION.el, generated from the headers of
;; NVIDIA/open-gpu-kernel-modules at that tag by `make nv-abi NV_TAG=...'.
;; A file is loaded only for exactly the version the kernel module
;; reports; there is no fallback to a near version.
;;
;; A file's status is `verified' once it has run on real hardware and
;; `generated' before that.

;;; Code:

(defvar nelisp-gpu-nv-abi-directory
  (expand-file-name "nv-abi"
                    (file-name-directory (or load-file-name buffer-file-name)))
  "Directory of the per-version data files.")

(defvar nelisp-gpu-nv-abi--versions nil
  "Alist of version strings to (VERSION STATUS CONSTANTS STRUCTS).")

(defconst nelisp-gpu-nv-abi-bootstrap
  '(nil bootstrap
    ((NV_IOCTL_MAGIC . 70)
     (NV_ESC_CHECK_VERSION_STR . 210)
     (NV_RM_API_VERSION_CMD_QUERY . 50))
    ((nv_ioctl_rm_api_version_t 72
      (cmd 0 4) (reply 4 4) (versionString 8 64))))
  "What it takes to ask for the version, before a data file is chosen.
src/nvidia/arch/nvalloc/unix/include/nv-ioctl.h and nv-ioctl-numbers.h.
The tests check that every data file agrees with these.")

(defvar nelisp-gpu-nv-abi-current nelisp-gpu-nv-abi-bootstrap
  "The ABI that the accessors read.")

(defun nelisp-gpu-nv-abi-define (version status constants structs)
  "Record the ABI of the driver VERSION.
STATUS is `verified' or `generated'.  CONSTANTS is an alist of C names to
numbers and STRUCTS a list of (C-TYPE SIZE (FIELD OFFSET SIZE)...)."
  (let ((old (assoc version nelisp-gpu-nv-abi--versions))
        (new (list version status constants structs)))
    (if old
        (setcdr old (cdr new))
      (push new nelisp-gpu-nv-abi--versions))))

(defun nelisp-gpu-nv-abi-load (version)
  "Return the ABI of the driver VERSION, or nil if there is no data file."
  ;; The string comes from the kernel and becomes part of a file name.
  (when (and (stringp version)
             (string-match-p "\\`[0-9]+\\(\\.[0-9]+\\)*\\'" version))
    (let ((file (expand-file-name (concat version ".el")
                                  nelisp-gpu-nv-abi-directory)))
      (when (file-exists-p file)
        (load file nil t t)
        (assoc version nelisp-gpu-nv-abi--versions)))))

(defun nelisp-gpu-nv-abi-status (abi)
  "Return the status of ABI."
  (nth 1 abi))

(defun nelisp-gpu-nv-abi-const (name)
  "Return the number of the C constant NAME."
  (let ((cell (assq name (nth 2 nelisp-gpu-nv-abi-current))))
    (unless cell
      (error "Unknown NVIDIA constant: %S" name))
    (cdr cell)))

(defun nelisp-gpu-nv-abi--struct (type)
  "Return the entry of the C structure TYPE."
  (or (assq type (nth 3 nelisp-gpu-nv-abi-current))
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
