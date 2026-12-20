import torch, time
for pinned in (True, False):
    x = torch.empty(512*2**20, dtype=torch.uint8, pin_memory=pinned); y = torch.empty_like(x, device='cuda')
    for _ in range(2): y.copy_(x, non_blocking=True)
    torch.cuda.synchronize(); t=time.time()
    for _ in range(10): y.copy_(x, non_blocking=True)
    torch.cuda.synchronize(); dt=time.time()-t
    print('pinned' if pinned else 'pageable', 'H2D GB/s', round(10*x.numel()/dt/1e9,2))
    t=time.time()
    for _ in range(10): x.copy_(y, non_blocking=True)
    torch.cuda.synchronize(); print('   D2H GB/s', round(10*x.numel()/(time.time()-t)/1e9,2))
