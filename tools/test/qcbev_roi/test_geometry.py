import unittest
from random import Random
from geometry import candidates,slices,key


class GeometryTest(unittest.TestCase):
    def test_union_and_copy_phase(self):
        rng=Random(3260233994)
        rows,cols=8,14
        H,W=928,1600
        for _ in range(500):
            ids=tuple(sorted(rng.sample(range(rows*cols),rng.randrange(1,50))))
            u,plans=candidates(H,W,rows,cols,ids,rng.choice((0,32,64)),4)
            ys,xs=zip(*(divmod(i,cols) for i in ids))
            def aligned(a,b,ph,dim):
                return a*ph//32*32,min(dim,((b+1)*ph+31)//32*32)
            y,r=aligned(min(ys),max(ys),H//rows,H)
            x,c=aligned(min(xs),max(xs),W//cols,W)
            self.assertEqual(u,(y,x,r,c))
            for name,plan in plans.items():
                cores=[]
                for group in plan:
                    n,h,w=key(group)
                    self.assertLessEqual(n,4)
                    for tile in group:
                        cores.append(tile.core)
                        y0,x0,y1,x1=tile.source
                        self.assertLessEqual(y1-y0,h)
                        self.assertLessEqual(x1-x0,w)
                        for s in (8,16,32,64):
                            native=H//((H+s-1)//s)
                            transfer=slices(tile,u,s,native,((H+s-1)//s,(W+s-1)//s))
                            if not transfer:
                                continue
                            dy,dx,sy,sx=transfer
                            self.assertEqual(dy.stop-dy.start,sy.stop-sy.start)
                            self.assertEqual(dx.stop-dx.start,sx.stop-sx.start)
                            self.assertEqual((dy.start-y//native)*s+y,sy.start*s+y0)
                            self.assertEqual((dx.start-x//native)*s+x,sx.start*s+x0)
                            self.assertLessEqual(sy.stop,(y1-y0+s-1)//s)
                            self.assertLessEqual(sx.stop,(x1-x0+s-1)//s)
                for i in ids:
                    y0=i//cols*(H//rows)
                    x0=i%cols*(W//cols)
                    if name=="strips":
                        for yy in range(y0//32,(y0+H//rows+31)//32):
                            for xx in range(x0//32,(x0+W//cols+31)//32):
                                self.assertEqual(sum(a<=yy*32<r and b<=xx*32<c for a,b,r,c in cores),1)
                        continue
                    self.assertTrue(any(a<=y0 and b<=x0 and r>=y0+H//rows and c>=x0+W//cols
                                        for a,b,r,c in cores),name)

if __name__=="__main__":
    unittest.main()
