;;; nelisp-gpu.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-

(require 'nelix-registry)

(nelix-package
 :name "nelisp-gpu"
 :version "0.3.0"
 :class 'emacs-package
 :systems
 '((x86_64-linux :source (:type url :url "file://dist/nelisp-gpu-0.3.0.tar.gz" :sha256 "sha256-55682ed86b8484a2582d768ca29cb5265cacc241b3023f8adb7e7a26cafdd929") :dependencies nil :install (:type build :build-system emacs-package :pname "nelisp-gpu" :load-paths ("lisp") :extra-data-paths ("LICENSE" "host/vkserver.c" "host/vkquery.c" "host/vkfeatures.h" "host/vkdraw.h" "README.org") :features (nelisp-gpu-server)))))

;;; nelisp-gpu.el ends here
