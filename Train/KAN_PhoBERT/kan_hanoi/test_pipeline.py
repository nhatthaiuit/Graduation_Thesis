import unittest
import numpy as np
import pandas as pd
import torch
from data import NUMERIC, CATEGORICAL, Preprocessor, read_data, split_data
from model import KANLinear


class PipelineTests(unittest.TestCase):
    def test_spline_partition_and_gradient(self):
        layer = KANLinear(2, 3)
        x = torch.linspace(-.999, .999, 60).reshape(30, 2).requires_grad_()
        self.assertTrue(torch.allclose(layer.basis(x).sum(-1), torch.ones_like(x), atol=1e-6))
        layer(x).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(layer.coeff.grad.abs().sum().item(), 0)
        # Compare autograd against finite differences in double precision.
        layer = layer.double()
        self.assertTrue(torch.autograd.gradcheck(layer, (torch.tensor([[.123, -.451]], dtype=torch.double, requires_grad=True),)))

    def test_real_data_splits_and_train_only_transform(self):
        d, _ = read_data('.')
        for mode in ['random', 'temporal', 'geographic']:
            s = split_data(d, mode)
            sets = [set(d.loc[s == a, 'group']) for a in ['train', 'val', 'test']]
            self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
            if mode == 'temporal':
                self.assertLess(d.loc[s == 'train', 'crawl_week'].max(), d.loc[s == 'val', 'crawl_week'].min())
                self.assertLess(d.loc[s == 'val', 'crawl_week'].max(), d.loc[s == 'test', 'crawl_week'].min())
            if mode == 'geographic':
                self.assertTrue(d.loc[s == 'test', 'geo_group'].eq('central').all())
                self.assertFalse(d.loc[s == 'train', 'geo_group'].eq('central').any())
        pre = Preprocessor().fit(d.iloc[:100])
        state = pre.state()
        unseen = d.iloc[:2].copy()
        unseen['district'] = '__UNSEEN__'
        x, c = pre.transform(unseen)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((c[:, CATEGORICAL.index('district')] == 0).all())
        self.assertEqual(state, pre.state())
        self.assertFalse(set(NUMERIC+CATEGORICAL) & {'price_vnd', 'log_price', 'is_luxury', 'is_outlier_price', 'is_price_area_mismatch', 'id'})
        x2, c2 = Preprocessor.restore(state).transform(unseen)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(c, c2)


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main()
