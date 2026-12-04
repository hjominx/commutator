"""Enhancers under test.

* surrogate (``tag dl``): a DICOM-domain enhancer, a reduced replication of Jeong et al. 2024
  (arXiv:2405.03684). It is a 2.5D U-Net with a contextual pathway (acquisition parameters,
  estimated noise, requested denoising strength), trained on many on-the-fly
  degradations. Modules: unet.py, torch_degrade.py, data.py, train.py.
* surrogate + commutator regulariser (``tag dl_eq``, fix F1): the same network trained
  with an additional |f(T y) - T f(y)| term (losses.py).
* classical (``tag classical``, control E3): non-local means tuned to the same noise
  reduction as ``dl`` on each scan (classical.py).

Inference on E1 pairs: infer.py (``cmt-enhance``). Each scan is enhanced independently
and sees only what a DICOM-domain product sees: header parameters and its own pixels.
"""
