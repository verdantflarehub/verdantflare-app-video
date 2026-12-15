import ctypes
import os
import unittest
import uuid
from unittest.mock import Mock, patch

from video_interpolation.gpu_guard import assigned_gpu, pin_leased_gpu, verify_gpu, check_memory, GPUMemoryUnavailable


GPU = 'GPU-29a56c24-484e-d51d-fac9-b141be9e24c5'


class GPUAllocationTest(unittest.TestCase):
    def test_low_memory_refuses_before_inference(self):
        self.torch.cuda.mem_get_info.return_value = (7 * 1024**3, 32 * 1024**3)
        with self.assertRaises(GPUMemoryUnavailable):
            check_memory(self.torch)

    def test_memory_gate_reports_actual_free_memory(self):
        self.torch.cuda.mem_get_info.return_value = (12 * 1024**3, 32 * 1024**3)
        self.assertEqual(check_memory(self.torch)['free_bytes_before'], 12 * 1024**3)

    def setUp(self):
        self.torch = Mock()
        self.torch.cuda.is_available.return_value = True
        self.torch.cuda.device_count.return_value = 1
        driver = Mock()
        driver.cuInit.return_value = 0
        driver.cuDeviceGet.return_value = 0

        def device_uuid(raw, device):
            ctypes.memmove(raw, uuid.UUID(GPU[4:]).bytes, 16)
            return 0

        driver.cuDeviceGetUuid.side_effect = device_uuid
        self.library = patch('video_interpolation.gpu_guard.ctypes.CDLL', return_value=driver)
        self.library.start()
        self.addCleanup(self.library.stop)

    @patch.dict(os.environ, {'LEASED_GPU_UUID': GPU, 'CUDA_VISIBLE_DEVICES': '1'})
    def test_lease_pins_before_cuda_and_checks_actual_uuid(self):
        leased = pin_leased_gpu()
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], GPU)
        self.assertEqual(verify_gpu(self.torch, '', 'time-slicing', leased), GPU)
        os.environ['LEASED_GPU_UUID'] = 'GPU-00000000-0000-0000-0000-000000000000'
        with self.assertRaisesRegex(RuntimeError, 'allocated_cuda_uuid_mismatch'):
            verify_gpu(self.torch, '', 'time-slicing', pin_leased_gpu())
        for invalid in ('', 'all', '0', GPU + ',' + GPU):
            os.environ['LEASED_GPU_UUID'] = invalid
            with self.assertRaisesRegex(RuntimeError, 'invalid_leased_gpu_uuid'):
                pin_leased_gpu()

    def test_native_assignment_matches_cuda_identity(self):
        self.assertEqual(verify_gpu(self.torch, '', 'time-slicing', GPU), GPU)

    def test_duplicate_base_image_environment_uses_concrete_assignment(self):
        raw = b'NVIDIA_VISIBLE_DEVICES=all\0NVIDIA_VISIBLE_DEVICES=' + GPU.encode() + b'\0'
        with patch('video_interpolation.gpu_guard.Path.read_bytes', return_value=raw):
            self.assertEqual(verify_gpu(self.torch, '', 'time-slicing'), GPU)

    def test_original_environment_must_have_one_concrete_assignment(self):
        for raw in (b'NVIDIA_VISIBLE_DEVICES=all\0',
                    ('NVIDIA_VISIBLE_DEVICES='+GPU+'\0NVIDIA_VISIBLE_DEVICES='+GPU+'\0').encode()):
            with self.subTest(raw=raw), patch('video_interpolation.gpu_guard.Path.read_bytes', return_value=raw), patch('video_interpolation.gpu_guard.subprocess.check_output', return_value=''), self.assertRaises(RuntimeError):
                assigned_gpu()

    def test_toolkit_consumed_assignment_requires_one_nvml_device_matching_cuda(self):
        with patch('video_interpolation.gpu_guard.Path.read_bytes', return_value=b'NVIDIA_VISIBLE_DEVICES=void\0'):
            with patch('video_interpolation.gpu_guard.subprocess.check_output', return_value=GPU+'\n'):
                self.assertEqual(verify_gpu(self.torch, '', 'time-slicing'), GPU)
            for output in ('', GPU+'\n'+GPU, 'GPU-00000000-0000-0000-0000-000000000000'):
                with patch('video_interpolation.gpu_guard.subprocess.check_output', return_value=output), self.assertRaises(RuntimeError):
                    verify_gpu(self.torch, '', 'time-slicing')

    def test_native_assignment_rejects_unbound_or_mismatched_devices(self):
        for visible in ('', 'all', '0', GPU + ',' + GPU, 'GPU-' + '0' * 36):
            with self.subTest(visible=visible), self.assertRaises(RuntimeError):
                verify_gpu(self.torch, '', 'time-slicing', visible)

    def test_legacy_allocation_remains_verified(self):
        self.assertEqual(verify_gpu(self.torch, GPU + ',NVIDIA,24564,100:;'), GPU)
        with self.assertRaises(RuntimeError):
            verify_gpu(self.torch, '')

    def test_native_mode_does_not_accept_legacy_or_multiple_devices(self):
        with self.assertRaises(RuntimeError):
            verify_gpu(self.torch, GPU + ',NVIDIA,24564,100:;', 'time-slicing', GPU)
        self.torch.cuda.device_count.return_value = 2
        with self.assertRaises(RuntimeError):
            verify_gpu(self.torch, '', 'time-slicing', GPU)


if __name__ == '__main__':
    unittest.main()
