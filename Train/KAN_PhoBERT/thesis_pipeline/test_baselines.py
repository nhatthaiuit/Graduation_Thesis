import unittest
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from common import load_experiment, metrics, NUMERIC, CATEGORICAL
from baselines import features, fit_encoding


class BaselineTests(unittest.TestCase):
    def test_saved_split_and_unknown_encoding(self):
        (train,val,test),manifest=load_experiment('random')
        self.assertEqual(manifest['counts'], {'train':21205,'val':2651,'test':2652})
        tree,linear=fit_encoding(features(train.head(100)))
        new=features(val.head(2))
        new['district']='__UNSEEN_DISTRICT__'
        new['area']=np.nan
        for encoder in [tree,linear]:
            x=encoder.transform(new)
            self.assertTrue(np.isfinite(x.data).all())
        self.assertFalse(set(NUMERIC+CATEGORICAL)&{'id','price_vnd','log_price','is_luxury','is_outlier_price'})

    def test_metrics_against_sklearn(self):
        y=np.array([20.,21.,22.,23.])
        pred=y+np.array([.1,-.2,.3,-.4])
        actual=metrics(y,pred)
        for suffix,a,b in [('log',y,pred),('vnd',np.exp(y),np.exp(pred))]:
            self.assertAlmostEqual(actual['rmse_'+suffix],np.sqrt(mean_squared_error(a,b)),places=5)
            self.assertAlmostEqual(actual['mae_'+suffix],mean_absolute_error(a,b),places=5)
            self.assertAlmostEqual(actual['r2_'+suffix],r2_score(a,b),places=10)


if __name__=='__main__':
    unittest.main()
