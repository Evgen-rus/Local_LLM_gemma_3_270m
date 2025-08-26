# -*- coding: utf-8 -*-
"""
Конфигурация логирования для Transformers.

Использование:
from config import setup_logging
setup_logging()
"""

from transformers.utils import logging as hf_logging


def setup_logging() -> None:
	"""Включает подробные логи уровня INFO для Transformers."""
	hf_logging.set_verbosity_info()


