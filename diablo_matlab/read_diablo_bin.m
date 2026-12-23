function fields = read_diablo_bin(path,nx,nz)
%READ_DIABLO_BIN Read physical [u,omega,w] output without dropping a trailer.
% SPDX-License-Identifier: GPL-2.0-or-later
if nargin < 2, nx = 256; end
if nargin < 3, nz = nx; end
fid = fopen(path,'rb','ieee-le'); assert(fid >= 0,'Cannot read %s.',path);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
head = fread(fid,1,'uint32');
assert(isequal(head,3*nx*nz*8),'Unexpected physical-record size.');
data = fread(fid,3*nx*nz,'double=>double');
tail = fread(fid,1,'uint32');
assert(numel(data) == 3*nx*nz && isequal(tail,head) ...
    && isempty(fread(fid,1,'uint8')),'Invalid or truncated BIN file.');
data = reshape(data,nx,nz,3);
fields.u = data(:,:,1); fields.omega = data(:,:,2); fields.w = data(:,:,3);
end
