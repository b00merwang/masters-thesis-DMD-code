% Cross-machine check: rank-1000 coordinates of run 1 (first 600 saves) computed on Sol (Code 157a dry run) against the
% same coordinates computed on the PC (POD backup, same basis code); and the rank-1000 bases themselves.
S = load('/scratch/bhwang10/k154/drive_mirror/long_157a_dry/coords_157a.mat','X','sel','rkAll','bases');
P = load('/home/bhwang10/pod_backup/coords_run_01.mat','X'); B = load('/home/bhwang10/pod_backup/pod_basis.mat','bases');
i1 = find(S.rkAll == 1000); Xs = S.X{1}(S.sel{i1},:); Xp = P.X(:,1:size(Xs,2));
d = abs(Xs-Xp); fprintf('run 1, %d saves: max |Sol - PC| %.3e, relative to max |X| %.3e; rows with relative difference > 1e-6: %d of 1000\n',size(Xs,2),max(d,[],'all'),max(d,[],'all')/max(abs(Xp),[],'all'),sum(max(d,[],2)./max(abs(Xp),[],2) > 1e-6));
r = max(d,[],2)./max(abs(Xp),[],2); [rs,ix] = sort(r,'descend'); fprintf('largest row differences: %s at rows %s\n',mat2str(rs(1:5)',3),mat2str(ix(1:5)'));
bs = S.bases{i1}; bp = B.bases{2}; fprintf('allocation identical: %d\n',isequal(bs.counts,bp.counts));
mx = 0; for t = 1:numel(bs.blocks), mx = max(mx,max(abs(abs(bs.blocks{t}.U)-abs(bp.blocks{t}.U)),[],'all')); end; fprintf('largest |abs(U_Sol)-abs(U_PC)| over all blocks: %.3e\n',mx);
