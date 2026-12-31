;;; nelisp-gpu.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-

(require 'nelix-registry)

(nelix-package
 :name "nelisp-gpu"
 :version "0.4.1"
 :class 'emacs-package
 :systems
 '((x86_64-linux :source (:type url :url "file://dist/nelisp-gpu-0.4.1.tar.gz" :sha256 "sha256-c7db19f4d711411ab954952973038c15f7941f376b12c8fbf5b7a352b50d0b6e") :dependencies nil :install (:type build :build-system emacs-package :pname "nelisp-gpu" :load-paths ("lisp") :extra-data-paths ("LICENSE" "host/vkserver.c" "host/vkquery.c" "host/vkfeatures.h" "host/vkdraw.h" "README.org") :features (nelisp-gpu-server)))))

;;; nelisp-gpu.el ends here
