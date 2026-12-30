;;; nelisp-gpu.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-

(require 'nelix-registry)

(nelix-package
 :name "nelisp-gpu"
 :version "0.1.0"
 :class 'emacs-package
 :systems
 '((x86_64-linux :source (:type url :url "file://dist/nelisp-gpu-0.1.0.tar.gz" :sha256 "sha256-a21273928323493e141b04ded310159371b464ad32e204358c1ccebf39db46a0") :dependencies nil :install (:type build :build-system emacs-package :pname "nelisp-gpu" :load-paths ("lisp") :extra-data-paths ("LICENSE" "host/vkserver.c" "host/vkquery.c" "host/vkfeatures.h" "README.org") :features (nelisp-gpu-server)))))

;;; nelisp-gpu.el ends here
