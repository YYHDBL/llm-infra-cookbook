from importlib.util import find_spec
import unittest

from capture_trace import dcgm_values


@unittest.skipUnless(find_spec("prometheus_client"), "在安装了 SGLang 的容器环境中验证 DCGM 解析")
class DcgmTest(unittest.TestCase):
    def test_keeps_device_index_and_drops_identifying_labels(self):
        rows = '\n'.join([
            '# HELP DCGM_FI_PROF_PIPE_TENSOR_ACTIVE Fraction',
            'DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{gpu="0",Hostname="example",UUID="GPU-fake"} 0.031',
            'DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{gpu="7",device="nvidia7"} 0.059',
            'DCGM_FI_PROF_DRAM_ACTIVE{gpu="0"} 0.09',
            'DCGM_FI_DEV_GPU_UTIL{gpu="0"} 97',
        ])
        self.assertEqual(dcgm_values(rows), {
            "tensor_active": {"0": 0.031, "7": 0.059}, "dram_active": {"0": 0.09},
        })
