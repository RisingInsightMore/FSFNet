import argparse
from .base_options import BaseOptions


class TestOptions(BaseOptions):
    def initialize(self):
        BaseOptions.initialize(self)
        self.parser.add_argument('--ntest', type=int, default=None, help='# of test examples (None for all).')
        self.parser.add_argument('--results_dir', type=str, default='./results/', help='saves results here.')
        self.parser.add_argument('--aspect_ratio', type=float, default=1.0, help='aspect ratio of result images')
        self.parser.add_argument('--phase', type=str, default='test', help='train, val, test, etc')
        self.parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to load?')
        self.parser.add_argument('--geometry', type=str, default='rot', help='pre-defined geometry transformation function: rot|vf|hf')
        self.parser.add_argument('--use_granular', action=argparse.BooleanOptionalAction, default=True,
                                 help='use the granularity-aware adaptive gating mechanism (GAGM)')
        self.parser.add_argument('--granular_alpha', type=float, default=1.0,
                                 help='GAGM progressive-fusion blending coefficient alpha at inference (default 1.0)')
        # Test-time preprocessing; the default resizes directly to fineSize without cropping.
        self.parser.add_argument('--test_preprocess', type=str, default='resize',
                                 choices=['resize', 'resize_and_crop', 'crop', 'none'],
                                 help='preprocessing for test images: resize (scale to fineSize), resize_and_crop (scale then center crop), crop (random crop, not recommended), none (use original size)')
        self.isTrain = False

