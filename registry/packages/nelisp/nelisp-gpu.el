;;; nelisp-gpu.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-

(require 'nelix-registry)

(nelix-package
 :name "nelisp-gpu"
 :version "0.2.0"
 :class 'emacs-package
 :systems
 '((x86_64-linux :source (:type url :url "file://dist/nelisp-gpu-0.2.0.tar.gz" :sha256 "sha256-1115efc1b106ff40e824e37885e8ae31e8d2d7e1898b3286fc0e8a6cfc0293b5") :dependencies nil :install (:type build :build-system emacs-package :pname "nelisp-gpu" :load-paths ("lisp") :extra-data-paths ("LICENSE" "host/vkserver.c" "host/vkquery.c" "host/vkfeatures.h" "README.org") :features (nelisp-gpu-server)))))

;;; nelisp-gpu.el ends here
