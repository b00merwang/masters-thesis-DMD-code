% Code 160b: fitting time of the final models of Code 157, from the times their own codes saved (PROTOCOL_160_efficiency_all_models.md).
% It fits nothing and reads no errors. Times are wall-clock seconds of one seed or network on the machine of the original fit; which
% machine that was comes from sol_160/compute160.py. A model without a final choice is left out; run again after the freeze.
clear; clc;
root = fullfile(userpath,'drive_mirror'); sd = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion'; R = struct('name',{},'seconds',{},'steps',{},'what',{});
A = load(fullfile(root,'long_157a','choices_157a.mat'),'tfit','tfS'); R(end+1) = row("EDMD",A.tfit,nan,"least-squares fit");
R(end+1) = row("two-scale, small part",A.tfS,nan,"least-squares fit, once; added to the EDMD's");
C = load(fullfile(root,'long_157c','choices_157c.mat'),'ch'); R(end+1) = row("reservoir",C.ch.tf,nan,"reservoir states and least-squares fit");
for k = ["b" "f" "g"; "FNO-64" "FNO-128" "FNO-128 two saves"]
    f = fullfile(root,"long_157"+k(1),"choices_157"+k(1)+".mat"); if ~isfile(f), fprintf('%s: no final choice yet, left out\n',k(2)); continue; end
    C = load(f,'ch'); R(end+1) = row(k(2),C.ch.tf,C.ch.iters,"training"); %#ok<SAGROW>
end
for k = ["diffusion" "U-Net"; "choice157d.json" "runs157h/choice157h.json"]
    f = fullfile(sd,k(2)); if ~isfile(f), fprintf('%s: no final choice yet, left out\n',k(1)); continue; end
    J = jsondecode(fileread(f)); s = zeros(1,numel(J.models)); n = s;
    for q = 1:numel(s), T = jsondecode(fileread(fullfile(sd,fileparts(J.models{q}),'train.json'))); s(q) = T.seconds; n(q) = T.steps; end
    assert(all(n == n(1)),'%s: the networks were trained for different numbers of steps',k(1)); R(end+1) = row(k(1),s,n(1),"training"); %#ok<SAGROW>
end
for k = ["a" "b"; "local EDMD" "local EDMD carried"]
    f = fullfile(root,'long_159',"choice159"+k(1)+".json"); if ~isfile(f), fprintf('%s: no final choice yet, left out\n',k(2)); continue; end
    J = jsondecode(fileread(f)); t = J.fit_seconds; note = "";
    if k(1) == "a", assert(numel(t) == 5 && max(t(4:5)) < 0.6*min(t(1:3)) && max(t(1:3)) < 1.01*min(t(1:3)),'the times of the local EDMD changed'); t = t(1:3); note = "; seeds 4 and 5 were interrupted and saved only the time of their last part"; end
    R(end+1) = row(k(2),t,nan,sprintf("least-squares fits, %d passes",J.passes)+note); %#ok<SAGROW>
end
fprintf('%-24s %5s %10s %10s %10s %12s %10s  %s\n','model','fits','mean h','min h','max h','all fits h','s per step','');
for r = R, s = r.seconds/3600; fprintf('%-24s %5d %10.3f %10.3f %10.3f %12.2f %10.3f  %s\n',r.name,numel(s),mean(s),min(s),max(s),sum(s),mean(r.seconds)/r.steps,r.what); end
out = fullfile(root,'long_160'); save(fullfile(out,'fit_times_160.mat'),'R'); fid = fopen(fullfile(out,'fit_times_160.json'),'w'); fprintf(fid,'%s',jsonencode(R,'PrettyPrint',true)); fclose(fid);

function r = row(name,s,n,what), r = struct('name',name,'seconds',double(s(:)'),'steps',n,'what',what); assert(all(isfinite(r.seconds) & r.seconds > 0),'%s: missing time',name); end
