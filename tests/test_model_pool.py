import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
from pickvar.model_pool import load_yolo,shared_models


class ModelPoolTests(unittest.TestCase):
    def test_live_weights_reused_but_offline_construction_stays_independent(self):
        factory=MagicMock(side_effect=lambda path:SimpleNamespace(predict=MagicMock(return_value=[path])))
        with patch.dict(sys.modules,{'ultralytics':SimpleNamespace(YOLO=factory),'ultralytics.cfg':SimpleNamespace(DEFAULT_CFG_DICT={})}),tempfile.TemporaryDirectory() as d:
            path=Path(d)/'weights.pt';path.write_bytes(b'one')
            with shared_models():
                first=load_yolo(path);second=load_yolo(path)
            self.assertIs(first,second);self.assertEqual(factory.call_count,1)
            first.predict('image');first._model.predict.assert_called_once_with('image')
            load_yolo(path);load_yolo(path);self.assertEqual(factory.call_count,3)
            path.write_bytes(b'changed checkpoint')
            with shared_models():third=load_yolo(path)
            self.assertIsNot(first,third)

    def test_auto_device_reuses_warmed_backend_selection(self):
        from pickvar.model_pool import _LockedModel
        model=MagicMock();proxy=_LockedModel(model)
        with patch.dict(sys.modules,{'ultralytics.cfg':SimpleNamespace(DEFAULT_CFG_DICT={})}):
            proxy.predict('warm',device='0')
            proxy.predict('live',device=None)
        self.assertEqual(model.predict.call_args.kwargs['device'],'0')
