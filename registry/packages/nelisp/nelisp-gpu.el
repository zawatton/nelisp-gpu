;;; nelisp-gpu.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-

(require 'nelix-registry)

(nelix-package
 :name "nelisp-gpu"
 :version "0.1.0"
 :class 'emacs-package
 :systems
 '((x86_64-linux :source (:type url :url "file://dist/nelisp-gpu-0.1.0.tar.gz" :sha256 "sha256-e73c5285afb1f8a23e33c5d3ec962838b367c3ba001504f4b3bbb7f9cccc69ce") :dependencies nil :install (:type build :build-system emacs-package :pname "nelisp-gpu" :load-paths ("lisp") :extra-data-paths ("host/vkserver.c" "host/vkquery.c" "host/vkfeatures.h" "README.org") :features (nelisp-gpu-server)))))

;;; nelisp-gpu.el ends here
