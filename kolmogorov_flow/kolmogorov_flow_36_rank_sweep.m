% Code 36: validation rank sweep. No NN training or test snapshots.
% Same 200-pair windows and four forecast origins as Code 34.
% Fit only the origin windows and three fitting-window checks.
clear; clc;
make_plots = true;
code33 = chooseFile(fullfile(pwd,'kolmogorov_high_rank_results', ...
    'pidmd_shift','shift_pidmd_validation.mat'), ...
    'Select shift_pidmd_validation.mat from Code 33');
R = load(code33,'cfg','prepared','source','snapshot','stamp');
prepared = chooseFile(R.prepared,'Select high_rank_dmd_prepared.mat');
S = load(prepared,'settings','source_file','snapshot_file','B_all', ...
    'snapshot_energy','geometry');
pod_source = chooseFile(R.source,'Select the original Code 1 SVD results');
snapshot = chooseFile(R.snapshot,'Select kolmogorov_velocity_snapshots.mat');
code34 = chooseFile(fullfile(fileparts(code33),'window_200', ...
    'window_comparison.mat'),'Select window_comparison.mat from Code 34');
T34 = load(code34,'cfg','horizon_table');
cfg.version = 1; cfg.ranks = [18 50 100 150 180 200];
cfg.w = 200; cfg.n_fit = 320; cfg.n_development = 400;
cfg.origins = [320 340 360 380]; cfg.horizons = [1 5 10 20];
cfg.grid = 256; cfg.batch = 16;
cfg.fit_check_ends = [201 260 320];
cfg.checked_ends = unique([cfg.fit_check_ends cfg.origins]);
cfg.symmetry_confirmed = false; cfg.test_evaluated = false;
cfg.selection = 'Minimum pooled 20-step full-field validation error within each method';
cfg.scope = 'DMD rank screening; not NN rank optimization or an independent test';
assert(max(cfg.ranks) <= cfg.w && all(diff(cfg.ranks)>0));
assert(S.settings.n_fit == cfg.n_fit && S.settings.n_development == cfg.n_development ...
    && S.settings.w == cfg.w && isequal(S.settings.origins,cfg.origins));
assert(R.cfg.r == 150 && T34.cfg.r == 150 && T34.cfg.w == cfg.w ...
    && isequal(T34.cfg.origins,cfg.origins) && isequal(T34.cfg.horizons,cfg.horizons));
meta = load(pod_source,'k','reader_fields','snapshot_indices','mean_removed');
assert(meta.k == cfg.grid && ~meta.mean_removed && isequal(meta.reader_fields(:)',[1 3]));
M = matfile(snapshot); indices = M.snapshot_indices; fields = M.reader_fields;
assert(isequal(fields(:)',[1 3]) && isequal(reshape(indices(1:400),[],1), ...
    reshape(meta.snapshot_indices(1:400),[],1)));
out = fullfile(fileparts(code33),'rank_sweep_36');
if ~isfolder(out), mkdir(out); end
reference_files = cell(2,1); reference_bases = cell(2,1);
for dimension = 1:2
    reference_files{dimension} = chooseFile(fullfile(fileparts(code33), ...
        sprintf('fourier_basis_dim_%d.mat',dimension)), ...
        'Select the matching Code 33 Fourier-basis file');
    D = load(reference_files{dimension},'bundle','saved_cfg','saved_stamp');
    assert(isequaln(D.saved_cfg,R.cfg) && isequal(D.saved_stamp,R.stamp));
    reference_bases{dimension} = D.bundle;
end
clear D
source_files = [{code33;prepared;pod_source;snapshot;code34};reference_files];
signature = zeros(numel(source_files),2);
for j = 1:numel(source_files)
    info = dir(source_files{j}); signature(j,:) = [info.bytes info.datenum];
end
fprintf('Ranks: '); fprintf('%d ',cfg.ranks); fprintf('\n');
fprintf('Five DMD cases per rank. Six checked windows per case.\n');
fprintf('Rank 200 is the square ordinary-DMD fit boundary for this window.\n');

%% Fitting-only spatial bases. Reuse completed preparation on reruns.
file = fullfile(out,'pod_bank.mat');
reuse = cacheMatches(file,cfg,signature);
if reuse
    D = load(file,'pod'); pod = D.pod; clear D
else
    fprintf('Projecting additional original POD modes...\n');
    Ufile = matfile(pod_source); P = double(Ufile.U_fit(:,1:max(cfg.ranks)));
    assert(norm(P'*P-eye(size(P,2)),'fro') < 1e-8);
    pod.B = zeros(max(cfg.ranks),cfg.n_development);
    old = min(size(S.B_all,1),size(pod.B,1));
    pod.B(1:old,:) = S.B_all(1:old,:);
    % MatFile subscripts must be increasing and equally spaced.
    check = 1:133:400; q = double(M.Q(:,check));
    assert(norm(P(:,1:old)'*q-pod.B(1:old,check),'fro') ...
        < 1e-9*max(1,norm(pod.B(1:old,check),'fro')));
    clear q
    for first = 1:cfg.batch:cfg.n_development
        last = min(first+cfg.batch-1,cfg.n_development);
        Q = double(M.Q(:,first:last));
        assert(norm(sum(Q.^2,1)-S.snapshot_energy(first:last)) ...
            < 1e-9*norm(S.snapshot_energy(first:last)));
        if old < size(pod.B,1)
            pod.B(old+1:end,first:last) = P(:,old+1:end)'*Q;
        end
        if mod(last,80)==0, fprintf('  POD snapshots through %d.\n',last); end
    end
    clear P Q
    saved_cfg = cfg; saved_signature = signature;
    save(file,'pod','saved_cfg','saved_signature','-v7.3');
end
banks = cell(2,1);
for dimension = 1:2
    file = fullfile(out,sprintf('fourier_bank_dim_%d.mat',dimension));
    if cacheMatches(file,cfg,signature)
        D = load(file,'bank'); bank = D.bank; clear D
        fprintf('Reusing Fourier/POD bank for dimension %d.\n',dimension);
    else
        bank = makeBank(M,S.snapshot_energy,cfg,dimension);
        saved_cfg = cfg; saved_signature = signature;
        save(file,'bank','saved_cfg','saved_signature','-v7.3');
    end
    banks{dimension} = bank;
end
clear bank

%% Evaluate all rank/method combinations.
methods = ["POD: ordinary";"Dim 1: ordinary";"Dim 1: piDMD"; ...
    "Dim 2: ordinary";"Dim 2: piDMD"];
basis_names = ["Original POD";"Fourier/POD: dim 1";"Fourier/POD: dim 2"];
nr = numel(cfg.ranks); cases = cell(nr,5); case_files = cell(nr,5);
basis_values = zeros(3*nr,7); basis_labels = strings(3*nr,1);
G = S.geometry{find(S.settings.ranks==150,1)};
for ri = 1:nr
    r = cfg.ranks(ri);
    bases = cell(3,1);
    bases{1} = struct('B',pod.B(1:r,:),'blocks',{{}},'shift',[], ...
        'parameters',r*r,'parseval_error',NaN);
    for dimension = 1:2
        bases{dimension+1} = rankBasis(banks{dimension},reference_bases{dimension}, ...
            r,cfg,dimension);
    end
    for b = 1:3
        row = (ri-1)*3+b; B = bases{b}.B;
        projection = cleanEnergy(S.snapshot_energy-sum(B.^2,1),S.snapshot_energy);
        fit = 1:cfg.n_fit; val = cfg.n_fit+1:cfg.n_development;
        fit_fraction = 1-sum(projection(fit))/sum(S.snapshot_energy(fit));
        if b>1
            assert(fit_fraction <= basis_values((ri-1)*3+1,2)+1e-8, ...
                'Fourier/POD fitting energy exceeded the optimal POD energy.');
        end
        basis_values(row,:) = [r,fit_fraction,sqrt(1-fit_fraction), ...
            sqrt(sum(projection(val))/sum(S.snapshot_energy(val))), ...
            max(sqrt(projection(val)./S.snapshot_energy(val))), ...
            bases{b}.parameters,bases{b}.parseval_error];
        basis_labels(row) = basis_names(b);
    end
    for k = 1:5
        case_files{ri,k} = fullfile(out,sprintf('rank_%03d_case_%d.mat',r,k));
        if cacheMatches(case_files{ri,k},cfg,signature)
            D = load(case_files{ri,k},'C'); C = D.C; clear D
            fprintf('Reusing rank %d, %s.\n',r,C.name);
        else
            b = 1; if k>1, b = floor(k/2)+1; end
            basis = bases{b};
            C = evaluateCase(basis,r,methods(k),ismember(k,[3 5]), ...
                S.snapshot_energy,G,cfg);
            C.code34_difference = NaN;
            if r == 150
                rows = T34.horizon_table.method == C.name;
                ref = T34.horizon_table(rows,:);
                assert(isequal(ref.steps(:),cfg.horizons(:)));
                reference = [ref.frozen_standard_error_Q,ref.frozen_preserved_error_Q, ...
                    ref.persistence_error_Q,ref.projection_error_Q];
                C.code34_difference = max(abs(C.metrics(:,2:5)-reference),[],'all');
                assert(C.code34_difference < 1e-7,'Rank-150 Code 34 control was not reproduced.');
            end
            saved_cfg = cfg; saved_signature = signature;
            save(case_files{ri,k},'C','saved_cfg','saved_signature','-v7.3');
            fprintf('Finished rank %d, %s: 20-step field error %.5g.\n', ...
                r,C.name,C.metrics(end,2));
        end
        cases{ri,k} = C;
    end
end

%% Tables and rank choices. Raw spectral RMSE is not compared across ranks.
basis_table = array2table(basis_values,'VariableNames', ...
    {'r','fitting_energy_fraction','fitting_projection_error_Q', ...
    'validation_projection_error_Q','max_validation_snapshot_error', ...
    'structured_operator_parameters','FFT_parseval_error'});
basis_table = addvars(basis_table,basis_labels,'Before',1,'NewVariableNames','basis');
condition_values = zeros(nr*5,9); validation_values = zeros(nr*5,6);
verification_values = zeros(nr*5,4); labels = strings(nr*5,1);
horizon_values = zeros(nr*5*numel(cfg.horizons),7);
horizon_labels = strings(size(horizon_values,1),1);
origin_values = zeros(nr*5*numel(cfg.origins),9);
origin_labels = strings(size(origin_values,1),1);
front = false(nr,5); selection = NaN(5,5);
for k = 1:5
    values = Inf(nr,2); projection = Inf(nr,1);
    for ri = 1:nr
        row = (ri-1)*5+k; C = cases{ri,k}; labels(row) = C.name;
        at_origin = ismember(cfg.checked_ends,cfg.origins);
        condition_values(row,:) = [C.r,C.parameters,numel(cfg.checked_ends), ...
            min(C.identified),max(C.condition),max(C.fit_error), ...
            max(C.spectral_radius(at_origin)),C.valid_at_checks,C.shift_commutator];
        validation_values(row,:) = [C.r,C.metrics(end,:)];
        verification_values(row,:) = [C.r,C.code34_difference, ...
            C.normal_equation_error,C.shift_commutator];
        rows = (row-1)*numel(cfg.horizons)+(1:numel(cfg.horizons));
        horizon_values(rows,:) = [repmat(C.r,numel(rows),1),cfg.horizons',C.metrics];
        horizon_labels(rows) = C.name;
        rows = (row-1)*numel(cfg.origins)+(1:numel(cfg.origins));
        [~,at] = ismember(cfg.origins,cfg.checked_ends);
        origin_values(rows,:) = [repmat(C.r,numel(rows),1),cfg.origins', ...
            C.condition(at)',C.spectral_radius(at)',C.origin_metrics];
        origin_labels(rows) = C.name;
        if C.valid_at_checks && all(isfinite(C.metrics(end,2:3)))
            values(ri,:) = C.metrics(end,2:3);
            projection(ri) = C.metrics(end,5);
        end
    end
    [best,at] = min(values(:,1)); [kept,at_kept] = min(values(:,2));
    if isfinite(best)
        selection(k,:) = [cfg.ranks(at),best,cfg.ranks(at_kept),kept,cases{at,k}.metrics(end,4)];
    end
    for ri = 1:nr
        if ~isfinite(values(ri,1)), continue; end
        dominates = projection <= projection(ri)+1e-12 & values(:,1) <= values(ri,1)+1e-12 ...
            & (projection < projection(ri)-1e-12 | values(:,1) < values(ri,1)-1e-12);
        front(ri,k) = ~any(dominates);
    end
end
condition_table = array2table(condition_values,'VariableNames', ...
    {'r','operator_parameters','checked_windows','min_identified_at_checks', ...
    'max_condition_at_checks','max_fit_error_at_checks','max_origin_abs_eig', ...
    'valid_at_checks','shift_commutator'});
condition_table = addvars(condition_table,labels,'Before',1,'NewVariableNames','method');
metric_names = {'error_B','standard_error_Q','preserved_error_Q', ...
    'persistence_error_Q','projection_error_Q'};
validation_table = array2table(validation_values,'VariableNames',[{'r'},metric_names]);
validation_table = addvars(validation_table,labels,'Before',1,'NewVariableNames','method');
validation_table.projection_forecast_front = reshape(front',[],1);
horizon_table = array2table(horizon_values,'VariableNames',[{'r','steps'},metric_names]);
horizon_table = addvars(horizon_table,horizon_labels,'Before',1,'NewVariableNames','method');
origin_table = array2table(origin_values,'VariableNames', ...
    [{'r','origin_snapshot','condition','spectral_radius'},metric_names]);
origin_table = addvars(origin_table,origin_labels,'Before',1,'NewVariableNames','method');
selection_table = array2table(selection,'VariableNames', ...
    {'rank_min_standard_error','standard_error_Q','rank_min_preserved_error', ...
    'preserved_error_Q','persistence_error_Q'});
selection_table = addvars(selection_table,methods,'Before',1,'NewVariableNames','method');
verification_table = array2table(verification_values,'VariableNames', ...
    {'r','code34_field_difference','normal_equation_error','shift_commutator'});
verification_table = addvars(verification_table,labels,'Before',1,'NewVariableNames','method');
disp(basis_table)
disp(condition_table)
disp(validation_table)
disp(selection_table)
disp(verification_table(verification_table.r==150,:))
save(fullfile(out,'rank_sweep.mat'),'cfg','source_files','signature','case_files', ...
    'basis_table','condition_table','validation_table','horizon_table','origin_table', ...
    'selection_table','verification_table','-v7.3');
writetable(basis_table,fullfile(out,'basis.csv'));
writetable(condition_table,fullfile(out,'conditioning.csv'));
writetable(validation_table,fullfile(out,'validation.csv'));
writetable(horizon_table,fullfile(out,'horizons.csv'));
writetable(origin_table,fullfile(out,'origins.csv'));
writetable(selection_table,fullfile(out,'rank_choices.csv'));
writetable(verification_table,fullfile(out,'verification.csv'));
fprintf('Saved rank sweep in %s\n',out);
if make_plots
    figure('Color','w','Name','Code 36 rank sweep');
    subplot(2,2,1); hold on
    for b=1:3
        rows = basis_table.basis==basis_names(b);
        plot(basis_table.r(rows),basis_table.validation_projection_error_Q(rows), ...
            'o-','DisplayName',basis_names(b));
    end
    xlabel('Real dimensions'); ylabel('Validation projection error'); grid on; legend('Location','best')
    for panel=2:4
        subplot(2,2,panel); hold on
        for k=1:5
            rows = validation_table.method==methods(k);
            if panel==2, y=validation_table.standard_error_Q(rows);
            elseif panel==3, y=validation_table.preserved_error_Q(rows);
            else, y=condition_table.max_condition_at_checks(rows); end
            if panel==4, semilogy(cfg.ranks,y,'o-','DisplayName',methods(k));
            else, plot(cfg.ranks,y,'o-','DisplayName',methods(k)); end
        end
        if panel<4, yline(validation_table.persistence_error_Q(1),'k:','Persistence','HandleVisibility','off'); end
        xlabel('Real dimensions'); grid on; legend('Location','best')
        if panel==2, ylabel('20-step standard field error');
        elseif panel==3, ylabel('20-step residual-preserved error');
        else, set(gca,'YScale','log'); ylabel('Largest checked window condition'); end
    end
    figure('Color','w','Name','Code 36 projection and forecast tradeoff'); hold on
    for k=1:5
        rows = validation_table.method==methods(k); T=validation_table(rows,:);
        plot(T.projection_error_Q,T.standard_error_Q,'o-','DisplayName',methods(k));
        for j=1:height(T)
            text(T.projection_error_Q(j),T.standard_error_Q(j),sprintf(' %d',T.r(j)));
        end
    end
    xlabel('Validation projection error'); ylabel('20-step standard field error');
    grid on; legend('Location','best'); hold off
end
disp('Code 36 finished. Rank screening on validation data only. No NN or test evaluation.');
disp('Ranks are compared by common full-field errors. These are not independent test results.');
disp('The tradeoff flag marks ranks not beaten on both projection and standard forecast error.');
disp('Identification was checked at six window ends. Audit all windows before new NN training.');
disp('Fourier/POD ranks are total real dimensions. Both shift directions remain hypotheses.');

function yes = cacheMatches(file,cfg,signature)
    yes = false;
    if ~isfile(file), return; end
    D = load(file,'saved_cfg','saved_signature');
    yes = isfield(D,'saved_cfg') && isfield(D,'saved_signature') ...
        && isequaln(D.saved_cfg,cfg) && isequal(D.saved_signature,signature);
end

function bank = makeBank(M,energy,cfg,dimension)
    k = cfg.grid; nf = cfg.n_fit; nq = k/2+1;
    weights = 2*ones(nq,1); weights([1 end]) = 1;
    Ffit = cell(nq,1); singular = cell(nq,1);
    for j=1:nq, Ffit{j}=complex(zeros(2*k,nf)); end
    fprintf('\nPreparing Fourier/POD rank bank, grid dimension %d...\n',dimension);
    for first=1:cfg.batch:nf
        last=min(first+cfg.batch-1,nf); Q=double(M.Q(:,first:last));
        F=fft(reshape(Q,k,k,2,[]),[],dimension)/sqrt(k);
        for j=1:nq, Ffit{j}(:,first:last)=modeBlock(F,j,dimension,k); end
        if mod(last,80)==0, fprintf('  Transformed fitting snapshots through %d.\n',last); end
    end
    clear Q F
    Ffit{1}=real(Ffit{1}); Ffit{end}=real(Ffit{end}); total=zeros(1,nf);
    for j=1:nq
        total=total+weights(j)*sum(abs(Ffit{j}).^2,1);
        singular{j}=svd(Ffit{j},'econ');
        if mod(j,16)==0 || j==nq, fprintf('  Decomposed wavenumber blocks %d/%d.\n',j,nq); end
    end
    bank.parseval_error=norm(total-energy(1:nf))/norm(energy(1:nf));
    assert(bank.parseval_error<1e-9);
    bank.counts=zeros(nq,numel(cfg.ranks));
    for ri=1:numel(cfg.ranks)
        bank.counts(:,ri)=allocateRanks(singular,weights,cfg.ranks(ri));
    end
    union_counts=max(bank.counts,[],2); selected=find(union_counts>0);
    bank.blocks=cell(numel(selected),1); bank.singular_values=singular;
    for t=1:numel(selected)
        j=selected(t); m=union_counts(j); [U,~,~]=svd(Ffit{j},'econ'); U=U(:,1:m);
        assert(norm(U'*U-eye(m),'fro')<1e-8);
        b.frequency_index=j; b.real_mode=weights(j)==1; b.U=U;
        b.coefficients=complex(zeros(m,cfg.n_development));
        b.coefficients(:,1:nf)=U'*Ffit{j}; bank.blocks{t}=b;
    end
    clear Ffit U b
    for first=nf+1:cfg.batch:cfg.n_development
        last=min(first+cfg.batch-1,cfg.n_development); Q=double(M.Q(:,first:last));
        F=fft(reshape(Q,k,k,2,[]),[],dimension)/sqrt(k);
        total=reshape(sum(abs(F).^2,[1 2 3]),1,[]);
        assert(norm(total-energy(first:last))<1e-9*norm(energy(first:last)));
        for t=1:numel(bank.blocks)
            b=bank.blocks{t};
            bank.blocks{t}.coefficients(:,first:last)=b.U'*modeBlock(F,b.frequency_index,dimension,k);
        end
    end
end

function basis = rankBasis(bank,reference,r,cfg,dimension)
    basis.B=zeros(r,cfg.n_development); basis.shift=zeros(r); basis.blocks={};
    basis.parameters=0; basis.parseval_error=bank.parseval_error;
    if r==150
        basis.B=reference.B; basis.shift=reference.shift; basis.parameters=reference.parameters;
        for j=1:numel(reference.blocks)
            b=reference.blocks{j};
            basis.blocks{j}=struct('rows',b.rows,'m',size(b.U,2),'real_mode',b.real_mode);
        end
        return
    end
    ri=find(cfg.ranks==r); next=1;
    for j=1:numel(bank.blocks)
        b=bank.blocks{j}; m=bank.counts(b.frequency_index,ri);
        if m==0, continue; end
        weight=2-double(b.real_mode); rows=next:next+weight*m-1; next=rows(end)+1;
        coefficient=b.coefficients(1:m,:); phase=-2*pi*(b.frequency_index-1)/cfg.grid;
        if b.real_mode
            basis.B(rows,:)=real(coefficient); basis.shift(rows,rows)=cos(phase)*eye(m);
        else
            basis.B(rows,:)=sqrt(2)*[real(coefficient);imag(coefficient)];
            basis.shift(rows,rows)=[cos(phase)*eye(m),-sin(phase)*eye(m); ...
                sin(phase)*eye(m),cos(phase)*eye(m)];
        end
        basis.blocks{end+1}=struct('rows',rows,'m',m,'real_mode',b.real_mode);
        basis.parameters=basis.parameters+weight*m*m;
    end
    assert(next-1==r,'Fourier real-dimension allocation failed.');
end

function C = evaluateCase(basis,r,name,is_pi,energy,G,cfg)
    C.name=name; C.r=r; C.B=basis.B; C.is_pi=is_pi; C.blocks=basis.blocks;
    C.parameters=r*r; if is_pi, C.parameters=basis.parameters; end
    nc=numel(cfg.checked_ends); C.A=zeros(r,r,numel(cfg.origins));
    C.condition=zeros(1,nc); C.identified=zeros(1,nc);
    C.fit_error=zeros(1,nc); C.spectral_radius=zeros(1,nc);
    C.normal_equation_error=0; C.shift_commutator=NaN;
    for j=1:nc
        o=cfg.checked_ends(j); X=C.B(:,o-cfg.w:o-1); Y=C.B(:,o-cfg.w+1:o);
        [A,c,id,normal]=fitModel(X,Y,basis.blocks,is_pi);
        C.condition(j)=c; C.identified(j)=id;
        C.fit_error(j)=norm(Y-A*X,'fro')/max(norm(Y,'fro'),eps);
        C.spectral_radius(j)=max(abs(eig(A)));
        C.normal_equation_error=max(C.normal_equation_error,normal);
        if ~isempty(basis.shift)
            defect=norm(A*basis.shift-basis.shift*A,'fro')/max(norm(A,'fro'),eps);
            if isnan(C.shift_commutator), C.shift_commutator=0; end
            C.shift_commutator=max(C.shift_commutator,defect);
        end
        at=find(cfg.origins==o); if ~isempty(at), C.A(:,:,at)=A; end
    end
    C.valid_at_checks=all(C.identified==r) && all(isfinite(C.condition)) ...
        && isfinite(C.normal_equation_error) && C.normal_equation_error<1e-7;
    if is_pi, assert(C.shift_commutator<1e-10,'piDMD shift check failed.'); end
    H=max(cfg.horizons); no=numel(cfg.origins); prediction=zeros(r,H,no); truth=prediction;
    for j=1:no
        o=cfg.origins(j); state=C.B(:,o);
        for h=1:H
            state=C.A(:,:,j)*state; prediction(:,h,j)=state; truth(:,h,j)=C.B(:,o+h);
        end
    end
    projection=cleanEnergy(energy-sum(C.B.^2,1),energy);
    PE=zeros(size(G.field_energy)); UE=PE;
    for j=1:no
        o=cfg.origins(j); target=o+(1:H); PE(1,:,j)=projection(target);
        UE(1,:,j)=cleanEnergy(G.persistence_energy(1,:,j) ...
            -sum((C.B(:,o)-C.B(:,target)).^2,1),energy(target));
    end
    C.metrics=zeros(numel(cfg.horizons),5); C.origin_metrics=zeros(no,5);
    for j=1:numel(cfg.horizons)
        h=cfg.horizons(j);
        C.metrics(j,:)=safeFields(prediction(:,1:h,:),truth(:,1:h,:), ...
            G.field_energy(:,1:h,:),PE(:,1:h,:),UE(:,1:h,:),G.persistence_energy(:,1:h,:));
    end
    for j=1:no
        C.origin_metrics(j,:)=safeFields(prediction(:,:,j),truth(:,:,j), ...
            G.field_energy(:,:,j),PE(:,:,j),UE(:,:,j),G.persistence_energy(:,:,j));
    end
end

function [A,condition,identified,normal] = fitModel(X,Y,blocks,is_pi)
    if ~is_pi
        [A,condition,identified]=fitMatrix(X,Y);
        normal=norm((Y-A*X)*X','fro')/max(norm(Y,'fro')*norm(X,'fro'),eps);
        return
    end
    A=zeros(size(X,1)); condition=0; identified=0; normal=0;
    for j=1:numel(blocks)
        b=blocks{j}; m=b.m; weight=2-double(b.real_mode);
        if b.real_mode, x=X(b.rows,:); y=Y(b.rows,:);
        else
            x=(X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
            y=(Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
        end
        [H,c,id]=fitMatrix(x,y); condition=max(condition,c); identified=identified+weight*id;
        normal=max(normal,norm((y-H*x)*x','fro')/max(norm(y,'fro')*norm(x,'fro'),eps));
        if b.real_mode, A(b.rows,b.rows)=real(H);
        else, A(b.rows,b.rows)=[real(H),-imag(H);imag(H),real(H)]; end
    end
end

function values = safeFields(prediction,truth,energy,projection,unresolved,persistence)
    if all(isfinite(prediction(:)))
        values=fieldMetrics(prediction,truth,energy,projection,unresolved,persistence);
    else
        total=sum(energy(:)); values=[Inf Inf Inf, ...
            sqrt(sum(persistence(:))/total),sqrt(sum(projection(:))/total)];
    end
end


function block = modeBlock(F,j,dimension,k)
    if dimension == 1, block = reshape(F(j,:,:,:),2*k,[]);
    else, block = reshape(F(:,j,:,:),2*k,[]); end
end


function counts = allocateRanks(s,weights,budget)
    % Conjugate Fourier pairs cost two real dimensions per complex POD mode.
    singles = zeros(0,2); pairs = zeros(0,2);
    for j = 1:numel(s)
        keep = min(numel(s{j}),floor(budget/weights(j)));
        values = [s{j}(1:keep).^2,repmat(j,keep,1)];
        if weights(j) == 1, singles = [singles;values];
        else, pairs = [pairs;values]; end
    end
    [~,order] = sort(singles(:,1),'descend'); singles = singles(order,:);
    [~,order] = sort(pairs(:,1),'descend'); pairs = pairs(order,:);
    e1 = [0;cumsum(singles(:,1))]; e2 = [0;2*cumsum(pairs(:,1))];
    best = -Inf; chosen = [];
    for n1 = 0:min(budget,size(singles,1))
        n2 = (budget-n1)/2;
        if n2 ~= floor(n2) || n2 > size(pairs,1), continue; end
        score = e1(n1+1)+e2(n2+1);
        if score > best
            best = score; chosen = [singles(1:n1,2);pairs(1:n2,2)];
        end
    end
    assert(isfinite(best),'Cannot allocate the requested real dimension.');
    counts = accumarray(chosen,1,[numel(s),1]);
    assert(sum(weights.*counts) == budget);
end


function [A,condition,identified] = fitMatrix(X,Y)
    [U,D,V] = svd(X,'econ'); s = diag(D);
    keep = s > max(size(X))*eps(max(s)); identified = sum(keep);
    A = ((Y*V(:,keep))./s(keep)')*U(:,keep)';
    condition = Inf;
    if identified == size(X,1), condition = s(1)/s(end); end
end


function values = fieldMetrics(prediction,truth,energy,projection,unresolved,persistence)
    difference = prediction-truth; e = norm(difference(:)); denominator = sqrt(sum(energy(:)));
    values = [e/max(norm(truth(:)),eps),hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator,sqrt(sum(projection(:)))/denominator];
end


function e = cleanEnergy(e,reference)
    assert(all(e(:) >= -1e-9*max(reference(:))),'Projection energy check failed.'); e = max(e,0);
end


function path = chooseFile(path,message)
    if isfile(path), return; end
    [file,folder] = uigetfile('*.mat',message);
    assert(~isequal(file,0),'No file selected.'); path = fullfile(folder,file);
end
