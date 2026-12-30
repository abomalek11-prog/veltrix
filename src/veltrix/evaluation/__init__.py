"""Evaluation against simulator ground truth.

This package is the ONLY place in `veltrix` allowed to read `truth/` (through
`truth.py`; the training scripts ask it for labels and for scoring). It measures how well
our rules and models recover what really happened. It is never imported by
code that builds features or serves predictions.
"""
