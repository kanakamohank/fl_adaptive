"""Per-batch training time for the REAL model, CPU vs MPS.

Uses src.core.models.get_model -- the same factory the clients use
(honest_client.py:24) -- and the same batch size the pipeline sets
(end_to_end_pipeline.py:103, client_batch_size=32).
"""
import sys, time, os
sys.path.insert(0, os.getcwd())
import torch
from src.core.models import get_model

BATCH, STEPS, WARM = 32, 30, 5

def bench(dev):
    torch.manual_seed(0)
    m = get_model('cifar_cnn').to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    lf = torch.nn.CrossEntropyLoss()
    x = torch.randn(BATCH, 3, 32, 32, device=dev)
    y = torch.randint(0, 10, (BATCH,), device=dev)
    def step():
        opt.zero_grad(); lf(m(x), y).backward(); opt.step()
    for _ in range(WARM): step()
    if dev == 'mps': torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(STEPS): step()
    if dev == 'mps': torch.mps.synchronize()
    return (time.perf_counter() - t0) / STEPS * 1000

print('torch', torch.__version__, '| cores', os.cpu_count(),
      '| mps', torch.backends.mps.is_available())
torch.set_num_threads(1)
c1 = bench('cpu'); print('cpu  1 thread : %6.1f ms/batch' % c1)
torch.set_num_threads(os.cpu_count())
cn = bench('cpu'); print('cpu %d threads : %6.1f ms/batch' % (os.cpu_count(), cn))
if torch.backends.mps.is_available():
    m = bench('mps'); print('mps          : %6.1f ms/batch  -> %.2fx vs 1-thread cpu' % (m, c1/m))
    print('VERDICT: MPS helps only if this ratio beats %d (cores you lose to it)' % os.cpu_count())
else:
    print('mps          : unavailable')
