function P = carried162(before,now,S)
% Code 162: the carried fields of the local EDMD (class Carried of sol_159/local_edmd.py, as used by physics162.py) in MATLAB, for
% the FNO and the reservoir computer (PROTOCOL_162_same_physics.md). before, now: velocities (n x n x 2 x B; dimension 1 is x,
% dimension 2 is z) at the last two saves. P (n x n x 12 x B): vorticity, velocity-sized state and stream function, half way along
% and at the start of the path of the fluid, each as a velocity change from the present save, (change-S.dm)./S.ds. S.passes: path passes.
% Works on the class and device of its inputs. carried162('check',file) compares it with fields saved by physics162.py.
if ischar(before), P = checkFile(now); return; end
n = size(now,1); B = size(now,4); m = 4*n; one = now(1)*0+1; f = [0:n/2-1, -n/2:-1]; [kz,kx] = meshgrid(f,f); kx = kx*one; kz = kz*one;
k = sqrt(kx.^2+kz.^2); inv = 1./max(k,0.5); inv(1,1) = 0; in = k > 0 & k <= n/2-1; toU = -1i*kz.*inv; toW = 1i*kx.*inv;
state = @(V) reshape(conj(toU).*fft2(V(:,:,1,:))+conj(toW).*fft2(V(:,:,2,:)),n,n,1,B).*in;
q = state(now); q0 = state(before); fine = @(F) refine(F,m); vel = @(a) fine(cat(3,toU.*a,toW.*a));
vNow = vel(q); vBefore = vel(q0); g = (0:n-1)'*2*pi/n*one; X0 = repmat(g,1,n,1,B); Z0 = repmat(g.',n,1,1,B);
powers = [1 0 -1]; est = [];
for p = 1:S.passes
    last = p == S.passes; pw = powers; if ~last, pw = 1; end
    c = zeros(n,n,numel(pw),B,'like',q); for j = 1:numel(pw), c(:,:,j,:) = kpow(k,pw(j)).*q; end
    C = fine(c); if isempty(est), at = @(s) vNow*(1+s)-vBefore*s; else, vA = vel(est); at = @(s) vNow*(1-s^2)+vBefore*(s*(s-1)/2)+vA*(s*(s+1)/2); end
    x = X0; z = Z0; h = 0.2/4; out = cell(1,2);
    for i = 0:3                                                        % fourth-order Runge-Kutta, backwards in time from the next save
        s = 1-i/4; [ax,az] = speed(at(s),x,z); F = at(s-1/8); [bx,bz] = speed(F,x-h/2*ax,z-h/2*az); [cx,cz] = speed(F,x-h/2*bx,z-h/2*bz); [dx,dz] = speed(at(s-1/4),x-h*cx,z-h*cz);
        x = x-h/6*(ax+2*bx+2*cx+dx); z = z-h/6*(az+2*bz+2*cz+dz);
        if i == 1 && last, out{1} = interp(C,x,z); elseif i == 3, out{2} = interp(C,x,z); end
    end
    D = fft2(cat(3,out{:})).*in; for j = 1:size(D,3), D(:,:,j,:) = D(:,:,j,:).*kpow(k,-pw(mod(j-1,numel(pw))+1)); end
    if ~last, est = D; end
end
D = D-q; P = zeros(n,n,12,B,'like',now); P(:,:,1:2:11,:) = real(ifft2(toU.*D)); P(:,:,2:2:12,:) = real(ifft2(toW.*D));
P = (P-repmat(reshape(S.dm,1,1,2),1,1,6))./repmat(reshape(S.ds,1,1,2),1,1,6);
end
function w = kpow(k,p), w = max(k,0.5).^p; w(1,1) = 0; end
function G = refine(F,m)
n = size(F,1); h = n/2-1; a = [1:h+1, n-h+1:n]; b = [1:h+1, m-h+1:m]; G = zeros(m,m,size(F,3),size(F,4),'like',F); G(b,b,:,:) = F(a,a,:,:); G = real(ifft2(G))*(m/n)^2;
end
function [u,w] = speed(F,x,z), v = interp(F,x,z); u = v(:,:,1,:); w = v(:,:,2,:); end
function v = interp(F,x,z)
% periodic cubic-convolution interpolation of the m x m fields F at the places (x,z) in radians
[m,~,C,B] = size(F); n = size(x,1); x = reshape(x,[],1,B)*(m/(2*pi)); z = reshape(z,[],1,B)*(m/(2*pi)); ix = floor(x); iz = floor(z); wx = weights(x-ix); wz = weights(z-iz);
off = m^2*reshape((0:C-1)+C*reshape(0:B-1,1,1,B),1,C,B); v = 0;
for a = 1:4
    jz = mod(iz+a-2,m)*m;
    for b = 1:4, j = double(jz+mod(ix+b-2,m))+1+off; v = v+wz{a}.*wx{b}.*reshape(F(j),n^2,C,B); end
end
v = reshape(v,n,n,C,B);
end
function w = weights(t), w = {(-t.^3+2*t.^2-t)/2,(3*t.^3-5*t.^2+2)/2,(-3*t.^3+4*t.^2+t)/2,(t.^3-t.^2)/2}; end
function d = checkFile(file)
r = @(s) h5read(file,['/' s]); S = struct('passes',double(r('passes')),'dm',double(r('dmean')),'ds',double(r('dstd'))); T = double(r('P')); d = zeros(1,3); V = {double(r('before')),double(r('now'))}; tic;
P = carried162(V{:},S); t1 = toc; d(1) = max(abs(P-T),[],'all')/max(abs(T),[],'all'); d(2) = norm(P(:)-T(:))/norm(T(:)); Q = carried162(single(V{1}),single(V{2}),S); d(3) = max(abs(double(Q)-T),[],'all')/max(abs(T),[],'all');
fprintf('carried fields, MATLAB against Python on %d states: largest difference %.1e of the largest entry (single precision %.1e), relative norm %.1e (%.2f s per state)\n',size(T,4),d(1),d(3),d(2),t1/size(T,4));
assert(d(1) < 1e-4 && d(3) < 1e-4,'the MATLAB fields differ from the Python ones');
end
