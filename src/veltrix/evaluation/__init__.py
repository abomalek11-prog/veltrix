"""Evaluation against simulator ground truth.

This package is the ONLY place allowed to read `truth/`. It measures how well
our rules and models recover what really happened. It is never imported by
code that builds features or serves predictions.
"""
