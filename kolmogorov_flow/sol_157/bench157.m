% Timing benchmark for the Code 157 job limits (no thesis data): dense Gram accumulation and Cholesky at EDMD sizes,
% and sparse reservoir updates at Code 155's density (0.01) for 40k, 80k and 160k nodes.
fprintf('threads %d\n',maxNumCompThreads);
n = 40000; G = zeros(n); P = randn(n,2001); tic; G = G+P(:,1:end-1)*P(:,1:end-1)'; t = toc; fprintf('Gram update n %d, 2000 samples: %.1f s (%.2f TFLOP/s)\n',n,t,2*n^2*2000/t/1e12);
G = G+n*eye(n); tic; [Rc,p] = chol(G); t = toc; fprintf('Cholesky n %d: %.1f s (%.2f TFLOP/s), p %d\n',n,t,n^3/3/t/1e12,p); clear G Rc P
for Nr = [40000 80000 160000]
    rng(1); W = sprandn(Nr,Nr,0.01); r = randn(Nr,1); tic; for t = 1:20, r = tanh(W*r/100); end; t1 = toc/20;
    R = randn(Nr,246); tic; for t = 1:3, R = tanh(W*R/100); end; t2 = toc/3;
    fprintf('reservoir %d nodes (nnz %.2g): W*r %.3f s per step -> %.1f h per 73,500 training steps; W*R (246 columns) %.2f s -> %.1f h per seed for 10 ridges x 2 runs x 70 steps\n', ...
        Nr,nnz(W),t1,t1*73500/3600,t2,t2*10*2*70/3600);
    clear W R r
end
