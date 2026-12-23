% Code 113b: step saved states with the Fortran binary that wrote them (PROTOCOL_113 Part B).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
cfg = diablo_config('case1'); op = diablo_operators(cfg); A = load(fullfile(root,'data_integrity_113.mat'),'R'); RA = A.R;
rel = @(a,b) norm(a(:)-b(:))/norm(b(:)); R = zeros(size(RA,1),6);
for i = 1:size(RA,1)
    run = RA(i,1); k = RA(i,2); k1 = RA(i,3); src = fullfile(root,sprintf('long_run_%d',run));
    w = tempname; mkdir(w); c = onCleanup(@() rmdir(w,'s'));
    copyfile(fullfile(src,'diablo_randphase'),fullfile(w,'diablo')); copyfile(fullfile(src,sprintf('diablo.saved.%07d',k)),fullfile(w,'diablo.start'));
    txt = fileread(fullfile(src,'input.dat')); txt = regexprep(txt,'(\n\s*)\d+(\s+0\.002\s)','$1100$2',1);
    fid = fopen(fullfile(w,'input.dat'),'w'); fwrite(fid,txt); fclose(fid);
    for f = {'grid_def','input_per.dat','input_th.dat'}, if isfile(fullfile(src,f{1})), copyfile(fullfile(src,f{1}),w); end, end
    [st,o] = system(sprintf('cd "%s" && ./diablo > log.txt 2>&1',w));
    out = dir(fullfile(w,'diablo.saved.*')); names = {out.name}; j = find(endsWith(names,sprintf('%07d',k1)));
    if st ~= 0 || isempty(j), fprintf('run %d %d: Fortran run failed (status %d, files: %s)\n',run,k,st,strjoin(names,' ')); disp(fileread(fullfile(w,'log.txt'))); R(i,:) = [run k k1 NaN RA(i,6) RA(i,7)]; continue, end
    s = diablo_restart('read',fullfile(w,names{j})); b = diablo_restart('read',fullfile(src,sprintf('diablo.saved.%07d',k1)));
    R(i,:) = [run k k1 rel(diablo_transform('inverse',s.omega,op),diablo_transform('inverse',b.omega,op)) RA(i,6) RA(i,7)];
    fprintf('run %d save %d->%d: Fortran stepped %.2e | MATLAB port %.2e | persistence %.3f | fake %.3f\n',run,k,k1,R(i,4),RA(i,5),R(i,5),R(i,6));
    clear c
end
pass = R(:,4) < 0.01*R(:,5); fprintf('pairs passing (Fortran stepped < 1%% of persistence): %d of %d\n',sum(pass),numel(pass));
save(fullfile(root,'data_integrity_113b.mat'),'R','-v7');
