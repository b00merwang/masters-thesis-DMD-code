function convert_saved_to_bin(run_folder,out_folder,first_index,original_folder)
%CONVERT_SAVED_TO_BIN Convert Fortran diablo.saved.N restarts into BIN files.
% Save at step 100*j becomes bin(first_index-1+j). Fields come from the stored
% CU1, COm, CU3 coefficients by the port's inverse transform (same writer as
% diablo_matlab.m). Seam check against the last original BIN uses only
% bin first_index-1 (start) and first_index (first new save). Files at or
% beyond the untouched test block are checked for count, size, finiteness only.
cfg = diablo_config('case1'); op = diablo_operators(cfg);
if ~isfolder(out_folder), mkdir(out_folder); end
files = dir(fullfile(run_folder,'diablo.saved.*'));
steps = sort(cellfun(@(s) str2double(s(end-6:end)),{files.name}));
assert(steps(1) == 0 && all(diff(steps) == 100),'Unexpected save steps.');
steps = steps(2:end); n = numel(steps);
bytes = 3*cfg.nx*cfg.nz*8; bad = 0;
for j = 1:n
    s = diablo_restart('read',fullfile(run_folder,sprintf('diablo.saved.%07d',steps(j))));
    assert(s.step == steps(j),'Header step mismatch at %d.',steps(j));
    u = diablo_transform('inverse',s.u_hat,op);
    om = diablo_transform('inverse',s.omega,op);
    w = diablo_transform('inverse',s.w_hat,op);
    f = cat(3,u,om,w); bad = bad + any(~isfinite(f(:)));
    path = fullfile(out_folder,sprintf('bin%05d',first_index-1+j));
    assert(~isfile(path),'Output exists: %s.',path);
    fid = fopen(path,'wb','ieee-le'); assert(fid >= 0);
    fwrite(fid,bytes,'uint32'); c = fwrite(fid,f,'double'); fwrite(fid,bytes,'uint32'); fclose(fid);
    assert(c == 3*cfg.nx*cfg.nz,'Incomplete write.');
end
fprintf('Wrote %d BIN files bin%05d-bin%05d; files with nonfinite values: %d\n', ...
    n,first_index,first_index-1+n,bad);
% Seam: start restart vs original last BIN, and step size across the seam.
r = @(p) read_diablo_bin(p,cfg.nx,cfg.nz);
s0 = diablo_restart('read',fullfile(run_folder,'diablo.saved.0000000'));
o = r(fullfile(original_folder,sprintf('bin%05d',first_index-1)));
op0 = diablo_transform('inverse',s0.omega,op);
fprintf('Start state vs original bin%05d (omega): %.2e\n',first_index-1, ...
    norm(op0-o.omega,'fro')/norm(o.omega,'fro'));
p = r(fullfile(original_folder,sprintf('bin%05d',first_index-2)));
a = r(fullfile(out_folder,sprintf('bin%05d',first_index)));
b = r(fullfile(out_folder,sprintf('bin%05d',first_index+1)));
rel = @(x,y) norm(x.omega-y.omega,'fro')/norm(y.omega,'fro');
fprintf('Relative omega change: %d->%d (original) %.3e | %d->%d (seam) %.3e | %d->%d (new) %.3e\n', ...
    first_index-2,first_index-1,rel(o,p),first_index-1,first_index,rel(a,o),first_index,first_index+1,rel(b,a));
d = dir(fullfile(out_folder,'bin*'));
fprintf('Count %d, all sizes %d bytes: %d\n',numel(d),bytes+8,all([d.bytes] == bytes+8));
end
