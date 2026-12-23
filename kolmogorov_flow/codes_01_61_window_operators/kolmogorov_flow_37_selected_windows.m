% Code 37: audit all windows at the two Code 36 candidate ranks.
% Direction 1: r=100. Direction 2: r=50.
% Each has an ordinary-DMD control. No NN or test evaluation.
clear; clc;
make_plots = true;

source = chooseFile(fullfile(pwd,'kolmogorov_high_rank_results', ...
    'pidmd_shift','rank_sweep_36','rank_sweep.mat'), ...
    'Select rank_sweep.mat from Code 36');

R = load(source,'cfg','case_files','source_files', ...
    'signature','selection_table');

cfg.version = 1;
cfg.ranks = [100 100 50 50];
cfg.dimensions = [1 1 2 2];
cfg.sweep_methods = [2 3 4 5];
cfg.w = 200;
cfg.p = 5;
cfg.n_fit = 320;
cfg.n_development = 400;
cfg.origins = [320 340 360 380];
cfg.horizons = [1 5 10 20];
cfg.fitting_operator_count = cfg.n_fit-cfg.w;
cfg.operator_end_snapshots = cfg.w+(1:cfg.n_development-cfg.w);
cfg.fitting_target_columns = cfg.p+1:cfg.fitting_operator_count;
cfg.selection_basis = ...
    'Candidate ranks from Code 36 standard field validation';
cfg.symmetry_confirmed = false;
cfg.test_evaluated = false;
cfg.previously_explored_record = true;

assert(R.cfg.w == cfg.w && R.cfg.n_fit == cfg.n_fit ...
    && R.cfg.n_development == cfg.n_development ...
    && isequal(R.cfg.origins,cfg.origins) ...
    && isequal(R.cfg.horizons,cfg.horizons));

assert(R.selection_table.rank_min_standard_error(3) == 100 ...
    && R.selection_table.rank_min_standard_error(5) == 50, ...
    'The Code 36 rank choices differ from the proposed candidates.');

assert(isequal(cfg.w+cfg.fitting_target_columns,206:320));

prepared = chooseFile(R.source_files{2}, ...
    'Select high_rank_dmd_prepared.mat');

info = dir(prepared);

assert(isequal([info.bytes info.datenum],R.signature(2,:)), ...
    'Code 30 changed after the rank sweep. Reproduce Code 36 first.');

S = load(prepared,'settings','snapshot_energy','geometry');
at = find(S.settings.ranks==150,1);
G = S.geometry{at};

out = fullfile(fileparts(source),'selected_windows_37');
if ~isfolder(out)
    mkdir(out);
end

info = dir(source);
sweep_stamp = [info.bytes info.datenum];
bank_files = cell(2,1);
banks = cell(2,1);

for dimension = 1:2
    bank_files{dimension} = chooseFile( ...
        fullfile(fileparts(source), ...
        sprintf('fourier_bank_dim_%d.mat',dimension)), ...
        'Select the matching Code 36 Fourier bank');

    D = load(bank_files{dimension}, ...
        'bank','saved_cfg','saved_signature');

    assert(isequaln(D.saved_cfg,R.cfg) ...
        && isequal(D.saved_signature,R.signature));

    banks{dimension} = D.bank;
end

clear D

cases = cell(4,1);
case_files = cell(4,1);

fprintf('Four cases, 200 operator windows each. No new FFT or POD.\n');
fprintf('Each case has 120 fitting operators and 115 clean fitting histories.\n');

for k = 1:4
    r = cfg.ranks(k);
    dimension = cfg.dimensions(k);
    ri = find(R.cfg.ranks==r);
    method_index = cfg.sweep_methods(k);

    old_file = R.case_files{ri,method_index};
    old_file = chooseFile(old_file, ...
        'Select the matching rank/method case from Code 36');

    info = dir(old_file);
    old_stamp = [info.bytes info.datenum];
    info = dir(bank_files{dimension});
    bank_stamp = [info.bytes info.datenum];
    stamp = [sweep_stamp;old_stamp;bank_stamp];

    case_files{k} = fullfile(out, ...
        sprintf('selected_window_case_%d.mat',k));

    reuse = false;

    if isfile(case_files{k})
        old = load(case_files{k},'C','saved_cfg','saved_stamp');

        reuse = isequaln(old.saved_cfg,cfg) ...
            && isequal(old.saved_stamp,stamp);
    end

    if reuse
        C = old.C;
        fprintf('Reusing %s, rank %d.\n',C.name,C.r);
    else
        D = load(old_file,'C','saved_cfg','saved_signature');
        reference = D.C;

        assert(isequaln(D.saved_cfg,R.cfg) ...
            && isequal(D.saved_signature,R.signature));

        assert(reference.r==r ...
            && reference.is_pi==ismember(k,[2 4]));

        [blocks,weights,shift,Bcheck] = ...
            bankLayout(banks{dimension},R.cfg,r);

        assert(norm(Bcheck-reference.B,'fro') ...
            < 1e-10*max(1,norm(reference.B,'fro')), ...
            'Fourier bank and Code 36 case use different coordinates.');

        C.name = reference.name;
        C.r = r;
        C.dimension = dimension;
        C.B = double(reference.B);
        C.shift = shift;
        C.kind = "ordinary";
        C.blocks = {};
        C.q = r*r;
        C.weights = ones(C.q,1);

        if reference.is_pi
            C.kind = "piDMD";
            C.blocks = blocks;
            C.weights = weights;
            C.q = numel(weights);
            assert(C.q==reference.parameters);
        end

        n = cfg.n_development-cfg.w;
        nf = cfg.fitting_operator_count;

        C.coefficients = zeros(C.q,n);
        C.spectra = complex(zeros(r,n));
        C.condition = zeros(1,n);
        C.identified = zeros(1,n);
        C.fit_error = zeros(1,n);
        C.packing_error = 0;
        C.spectrum_check_error = 0;
        C.shift_error = 0;
        C.code36_operator_difference = 0;
        C.spectrum_checked_windows = [1 nf n];
        C.checked_windows = 1:n;

        fprintf('\nAuditing %s, r=%d, %d independent coefficients...\n', ...
            C.name,r,C.q);

        for j = 1:n
            [p,condition,identified,residual] = ...
                fitWindow(C,j,j+cfg.w);

            C.coefficients(:,j) = p;
            C.condition(j) = condition;
            C.identified(j) = identified;
            C.fit_error(j) = residual;
            C.spectra(:,j) = coefficientSpectrum(C,p);

            A = decode(C,p);
            weighted_norm = sqrt(sum(C.weights.*p.^2));

            C.packing_error = max(C.packing_error, ...
                abs(norm(A,'fro')-weighted_norm) ...
                /max(norm(A,'fro'),eps));

            C.shift_error = max(C.shift_error, ...
                norm(A*shift-shift*A,'fro') ...
                /max(norm(A,'fro'),eps));

            if C.kind=="piDMD" ...
                    && ismember(j,C.spectrum_checked_windows)

                C.spectrum_check_error = ...
                    max(C.spectrum_check_error, ...
                    sqrt(matchCost(C.spectra(:,j),eig(A))/r));
            end

            origin = find(cfg.origins==j+cfg.w);

            if ~isempty(origin)
                Aref = reference.A(:,:,origin);

                C.code36_operator_difference = max( ...
                    C.code36_operator_difference, ...
                    norm(A-Aref,'fro')/max(norm(Aref,'fro'),eps));
            end

            if mod(j,25)==0
                fprintf('  Finished window %d of %d.\n',j,n);
            end
        end

        assert(all(isfinite(C.coefficients(:))) ...
            && all(isfinite(C.spectra(:))));

        assert(C.packing_error<1e-10 ...
            && C.spectrum_check_error<1e-6);

        assert(C.code36_operator_difference<1e-8, ...
            'Code 36 origin operators were not reproduced.');

        if C.kind=="piDMD"
            assert(C.shift_error<1e-10, ...
                'Shift structure check failed.');
        end

        C.ready_for_nn = all(C.identified==r) ...
            && all(isfinite(C.condition));

        % Only fitting operators determine normalization.
        C.scales.mu = mean(C.coefficients(:,1:nf),2);
        C.scales.sigma = ...
            max(std(C.coefficients(:,1:nf),0,2),1e-6);

        Zfit = (C.coefficients(:,1:nf)-C.scales.mu) ...
            ./C.scales.sigma;

        C.scales.delta = max(std(diff(Zfit,1,2),0,2),1e-3);
        C.fit_targets = cfg.fitting_target_columns;
        C.operator_end_snapshots = cfg.operator_end_snapshots;

        C.input_policy = ...
            'Past coefficients only; fitting-only scales; no time or frequency input';

        C.geometry = geometry(C.B,S.snapshot_energy,G,cfg);

        fprintf('  Scoring frozen, rolling, and measured-future diagnostics...\n');

        [C.frozen,C.diagnostic, ...
            C.rolling_previous,C.rolling_diagnostic] = ...
            baselines(C,cfg);

        C.code36_field_difference = max( ...
            abs(C.frozen(:,3:7)-reference.metrics),[],'all');

        assert(C.code36_field_difference<1e-8, ...
            'Code 36 field forecasts were not reproduced.');

        C.source_case = old_file;
        saved_cfg = cfg;
        saved_stamp = stamp;

        save(case_files{k},'C','saved_cfg','saved_stamp','-v7.3');
    end

    cases{k} = C;
    clear C old D reference blocks weights shift Bcheck Zfit
end

%% Tables.

method = strings(4,1);
protocol = zeros(4,7);
windows = zeros(4,10);
validation = zeros(4,9);
rolling = zeros(4,9);
checks = zeros(4,7);
horizon_values = zeros(16,10);
horizon_method = strings(16,1);

for k=1:4
    C=cases{k};
    method(k)=C.name;
    nf=cfg.fitting_operator_count;
    fit=1:nf;
    val=nf+1:numel(C.condition);

    protocol(k,:)=[C.r,C.q,cfg.w,cfg.p,nf, ...
        numel(C.fit_targets),C.ready_for_nn];

    windows(k,:)=[C.r,min(C.identified(fit)), ...
        min(C.identified(val)), ...
        max(C.condition(fit)),max(C.condition(val)), ...
        max(C.fit_error(fit)),max(C.fit_error(val)), ...
        max(abs(C.spectra(:,fit)),[],'all'), ...
        max(abs(C.spectra(:,val)),[],'all'),C.ready_for_nn];

    f=C.frozen(end,:);
    d=C.diagnostic(end,:);

    validation(k,:)=[C.r,f(1:2),f(4:5),d(4:5),f(6:7)];

    f=C.rolling_previous;
    d=C.rolling_diagnostic;

    rolling(k,:)=[C.r,f(1:2),f(4:5),d(4:5),f(6:7)];

    checks(k,:)=[C.r,numel(C.checked_windows), ...
        C.code36_operator_difference,C.code36_field_difference, ...
        C.packing_error,C.spectrum_check_error,C.shift_error];

    rows=(k-1)*4+(1:4);
    horizon_method(rows)=C.name;

    horizon_values(rows,:)=[repmat(C.r,4,1),cfg.horizons', ...
        C.frozen(:,1:2),C.frozen(:,4:5), ...
        C.diagnostic(:,4:5),C.frozen(:,6:7)];
end

protocol_table=array2table(protocol,'VariableNames', ...
    {'r','independent_coefficients','window_pairs','history', ...
    'fitting_operators','fitting_examples','ready_for_nn'});

protocol_table=addvars(protocol_table,method,'Before',1);

window_table=array2table(windows,'VariableNames', ...
    {'r','minimum_fitting_rank','minimum_validation_rank', ...
    'max_fitting_condition','max_validation_condition', ...
    'max_fitting_fit_error','max_validation_fit_error', ...
    'max_fitting_abs_eig','max_validation_abs_eig','ready_for_nn'});

window_table=addvars(window_table,method,'Before',1);

names={'r','frozen_operator_RMSE','frozen_spectrum_RMSE', ...
    'frozen_standard_error_Q','frozen_preserved_error_Q', ...
    'diagnostic_standard_error_Q','diagnostic_preserved_error_Q', ...
    'persistence_error_Q','projection_error_Q'};

validation_table=array2table(validation,'VariableNames',names);
validation_table=addvars(validation_table,method,'Before',1);

names{2}='previous_operator_RMSE';
names{3}='previous_spectrum_RMSE';
names{4}='previous_standard_error_Q';
names{5}='previous_preserved_error_Q';

one_step_table=array2table(rolling,'VariableNames',names);
one_step_table=addvars(one_step_table,method,'Before',1);

horizon_table=array2table(horizon_values,'VariableNames', ...
    [{'r','steps'},validation_table.Properties.VariableNames(3:end)]);

horizon_table=addvars(horizon_table,horizon_method, ...
    'Before',1,'NewVariableNames','method');

verification_table=array2table(checks,'VariableNames', ...
    {'r','audited_windows','code36_operator_difference', ...
    'code36_field_difference','packing_error', ...
    'spectrum_check_error','shift_commutator'});

verification_table=addvars(verification_table,method,'Before',1);

disp(protocol_table)
disp(window_table)
disp(validation_table)
disp(one_step_table)
disp(verification_table)

save(fullfile(out,'selected_window_comparison.mat'), ...
    'cfg','source','prepared','case_files','bank_files', ...
    'protocol_table','window_table','validation_table', ...
    'one_step_table','horizon_table','verification_table','-v7.3');

writetable(protocol_table,fullfile(out,'protocol.csv'));
writetable(window_table,fullfile(out,'windows.csv'));
writetable(validation_table,fullfile(out,'validation.csv'));
writetable(one_step_table,fullfile(out,'one_step.csv'));
writetable(horizon_table,fullfile(out,'horizons.csv'));
writetable(verification_table,fullfile(out,'verification.csv'));

fprintf('Saved selected-rank audit in %s\n',out);

%% Native MATLAB plots.

if make_plots
    labels=method+", r="+string(cfg.ranks');

    figure('Color','w','Name','Code 37 all-window audit');

    subplot(2,1,1);
    hold on

    for k=1:4
        semilogy(cfg.operator_end_snapshots,cases{k}.condition, ...
            'DisplayName',labels(k));
    end

    set(gca,'YScale','log');
    xline(320,'k--','Fitting cutoff','HandleVisibility','off');
    xlabel('Window end snapshot');
    ylabel('Window condition number');
    grid on
    legend('Location','best')

    subplot(2,1,2);
    hold on

    for k=1:4
        plot(cfg.operator_end_snapshots, ...
            max(abs(cases{k}.spectra),[],1), ...
            'DisplayName',labels(k));
    end

    yline(1,'k:','HandleVisibility','off');
    xline(320,'k--','Fitting cutoff','HandleVisibility','off');
    xlabel('Window end snapshot');
    ylabel('Spectral radius');
    grid on
    legend('Location','best')

    figure('Color','w','Name','Code 37 autonomous baselines');

    for panel=1:2
        subplot(1,2,panel);
        hold on

        for k=1:4
            plot(cfg.horizons,cases{k}.frozen(:,3+panel), ...
                'o-','DisplayName',labels(k));
        end

        plot(cfg.horizons,cases{1}.frozen(:,6),'k:', ...
            'DisplayName','Field persistence');

        xlabel('Forecast steps');
        ylabel('Relative field error');
        grid on
        legend('Location','best')

        if panel==1
            title('Standard reconstruction');
        else
            title('Residual preserved');
        end
    end
end

disp('Code 37 finished. All 200 windows per case were audited. No NN or test evaluation.');
disp('Scales use only the first 120 fitting operators. There are 115 clean fitting times.');
disp('Future operators are diagnostic targets. Autonomous forecasts use no observations after each origin.');
disp('Compare spectra against each method''s own baseline. Rank choices came from field validation.');

if all(protocol_table.ready_for_nn)
    disp('All four cases passed the full-row-rank checks and are prepared for NN training.');
else
    disp('Some cases failed identification checks. Inspect ready_for_nn before training.');
end

%% Local functions.

function [blocks,weights,shift,B] = bankLayout(bank,sweep_cfg,r)
    ri=find(sweep_cfg.ranks==r);
    assert(isscalar(ri));

    blocks={};
    weights=zeros(0,1);
    shift=zeros(r);
    B=zeros(r,sweep_cfg.n_development);
    next=1;

    for j=1:numel(bank.blocks)
        b=bank.blocks{j};
        m=bank.counts(b.frequency_index,ri);

        if m==0
            continue
        end

        factor=2-double(b.real_mode);
        rows=next:next+factor*m-1;
        next=rows(end)+1;

        count=factor*m*m;
        indices=numel(weights)+(1:count);

        blocks{end+1}=struct( ...
            'rows',rows,'m',m,'real_mode',b.real_mode, ...
            'frequency_index',b.frequency_index,'indices',indices);

        weights=[weights;factor*ones(count,1)];

        c=b.coefficients(1:m,:);
        phase=-2*pi*(b.frequency_index-1)/sweep_cfg.grid;

        if b.real_mode
            B(rows,:)=real(c);
            shift(rows,rows)=cos(phase)*eye(m);
        else
            B(rows,:)=sqrt(2)*[real(c);imag(c)];

            shift(rows,rows)=[ ...
                cos(phase)*eye(m),-sin(phase)*eye(m); ...
                sin(phase)*eye(m),cos(phase)*eye(m)];
        end
    end

    assert(next-1==r,'Fourier dimension allocation failed.');
end

function [p,condition,identified,residual] = fitWindow(C,first,last)
    X=C.B(:,first:last-1);
    Y=C.B(:,first+1:last);

    if C.kind=="ordinary"
        [A,condition,identified]=leastSquares(X,Y);
        p=A(:);
        residual=norm(Y-A*X,'fro')/max(norm(Y,'fro'),eps);
    else
        p=zeros(C.q,1);
        condition=0;
        identified=0;
        squared_error=0;

        for j=1:numel(C.blocks)
            b=C.blocks{j};
            m=b.m;

            if b.real_mode
                x=X(b.rows,:);
                y=Y(b.rows,:);
                weight=1;
            else
                x=(X(b.rows(1:m),:) ...
                    +1i*X(b.rows(m+1:end),:))/sqrt(2);

                y=(Y(b.rows(1:m),:) ...
                    +1i*Y(b.rows(m+1:end),:))/sqrt(2);

                weight=2;
            end

            [A,c,id]=leastSquares(x,y);

            if b.real_mode
                p(b.indices)=real(A(:));
            else
                p(b.indices)=[real(A(:));imag(A(:))];
            end

            condition=max(condition,c);
            identified=identified+weight*id;
            squared_error=squared_error+weight*norm(y-A*x,'fro')^2;
        end

        residual=sqrt(squared_error)/max(norm(Y,'fro'),eps);
    end
end

function A = decode(C,p)
    if C.kind=="ordinary"
        A=reshape(p,C.r,C.r);
        return
    end

    A=zeros(C.r);

    for j=1:numel(C.blocks)
        b=C.blocks{j};
        m=b.m;
        values=p(b.indices);
        re=reshape(values(1:m*m),m,m);

        if b.real_mode
            A(b.rows,b.rows)=re;
        else
            im=reshape(values(m*m+1:end),m,m);
            A(b.rows,b.rows)=[re,-im;im,re];
        end
    end
end

function e = coefficientSpectrum(C,p)
    if C.kind=="ordinary"
        e=eig(reshape(p,C.r,C.r));
        return
    end

    e=complex(zeros(C.r,1));
    next=1;

    for j=1:numel(C.blocks)
        b=C.blocks{j};
        m=b.m;
        values=p(b.indices);
        A=reshape(values(1:m*m),m,m);

        if ~b.real_mode
            A=A+1i*reshape(values(m*m+1:end),m,m);
        end

        roots=eig(A);

        if ~b.real_mode
            roots=[roots;conj(roots)];
        end

        e(next:next+numel(roots)-1)=roots;
        next=next+numel(roots);
    end
end

function [A,condition,identified] = leastSquares(X,Y)
    [U,D,V]=svd(X,'econ');
    s=diag(D);
    keep=s>max(size(X))*eps(max(s));
    identified=sum(keep);

    A=((Y*V(:,keep))./s(keep)')*U(:,keep)';
    condition=Inf;

    if identified==size(X,1)
        condition=s(1)/s(end);
    end
end

function V = geometry(B,energy,G,cfg)
    V.field_energy=G.field_energy;
    V.persistence_energy=G.persistence_energy;
    V.rolling_field_energy=G.rolling_field_energy;
    V.rolling_persistence_energy=G.rolling_persistence_energy;

    residual=cleanEnergy(energy-sum(B.^2,1),energy);
    H=max(cfg.horizons);

    V.projection_energy=zeros(size(G.field_energy));
    V.unresolved_energy=V.projection_energy;

    for j=1:numel(cfg.origins)
        o=cfg.origins(j);
        target=o+(1:H);

        V.projection_energy(1,:,j)=residual(target);

        V.unresolved_energy(1,:,j)=cleanEnergy( ...
            G.persistence_energy(1,:,j) ...
            -sum((B(:,o)-B(:,target)).^2,1),energy(target));
    end

    target=cfg.n_fit+1:cfg.n_development;

    V.rolling_projection_energy=reshape(residual(target),1,[]);

    V.rolling_unresolved_energy=cleanEnergy( ...
        reshape(G.rolling_persistence_energy,1,[]) ...
        -sum((B(:,target-1)-B(:,target)).^2,1),energy(target));
end

function [frozen,diagnostic,previous,observed] = baselines(C,cfg)
    H=max(cfg.horizons);
    no=numel(cfg.origins);
    bf=zeros(C.r,H,no);
    bd=bf;
    truth=bf;
    op_error=zeros(1,H,no);
    spectral_error=op_error;

    for j=1:no
        o=cfg.origins(j);
        index=o-cfg.w;

        A0=decode(C,C.coefficients(:,index));
        sf=C.B(:,o);
        sd=sf;

        for h=1:H
            sf=A0*sf;
            sd=decode(C,C.coefficients(:,index+h))*sd;

            bf(:,h,j)=sf;
            bd(:,h,j)=sd;
            truth(:,h,j)=C.B(:,o+h);

            delta=C.coefficients(:,index) ...
                -C.coefficients(:,index+h);

            op_error(1,h,j)=sum(C.weights.*delta.^2);

            spectral_error(1,h,j)=matchCost( ...
                C.spectra(:,index),C.spectra(:,index+h));
        end
    end

    V=C.geometry;
    frozen=zeros(numel(cfg.horizons),7);
    diagnostic=frozen;

    for j=1:numel(cfg.horizons)
        h=cfg.horizons(j);

        frozen(j,:)=[ ...
            sqrt(sum(op_error(:,1:h,:),'all')/(C.r^2*h*no)), ...
            sqrt(sum(spectral_error(:,1:h,:),'all')/(C.r*h*no)), ...
            fieldMetrics(bf(:,1:h,:),truth(:,1:h,:), ...
            V.field_energy(:,1:h,:),V.projection_energy(:,1:h,:), ...
            V.unresolved_energy(:,1:h,:),V.persistence_energy(:,1:h,:))];

        diagnostic(j,:)=[0,0, ...
            fieldMetrics(bd(:,1:h,:),truth(:,1:h,:), ...
            V.field_energy(:,1:h,:),V.projection_energy(:,1:h,:), ...
            V.unresolved_energy(:,1:h,:),V.persistence_energy(:,1:h,:))];
    end

    target=cfg.n_fit+1:cfg.n_development;
    N=numel(target);
    bp=zeros(C.r,N);
    bo=bp;
    op=0;
    sp=0;

    for j=1:N
        index=target(j)-cfg.w;

        bp(:,j)=decode(C,C.coefficients(:,index-1)) ...
            *C.B(:,target(j)-1);

        bo(:,j)=decode(C,C.coefficients(:,index)) ...
            *C.B(:,target(j)-1);

        delta=C.coefficients(:,index)-C.coefficients(:,index-1);

        op=op+sum(C.weights.*delta.^2);
        sp=sp+matchCost(C.spectra(:,index-1),C.spectra(:,index));
    end

    previous=[sqrt(op/(C.r^2*N)),sqrt(sp/(C.r*N)), ...
        fieldMetrics(bp,C.B(:,target),V.rolling_field_energy, ...
        V.rolling_projection_energy,V.rolling_unresolved_energy, ...
        V.rolling_persistence_energy)];

    observed=[0,0, ...
        fieldMetrics(bo,C.B(:,target),V.rolling_field_energy, ...
        V.rolling_projection_energy,V.rolling_unresolved_energy, ...
        V.rolling_persistence_energy)];
end

function values = fieldMetrics( ...
        prediction,truth,energy,projection,unresolved,persistence)

    difference=prediction-truth;
    e=norm(difference(:));
    denominator=sqrt(sum(energy(:)));

    values=[ ...
        e/max(norm(truth(:)),eps), ...
        hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator, ...
        sqrt(sum(projection(:)))/denominator];
end

function value = matchCost(a,b)
    scale=max([1;abs(a);abs(b)]);
    cost=abs(a/scale-b.'/scale).^2;
    order=minimumAssignment(cost);
    difference=scale*abs(a/scale-b(order)/scale);
    value=sum(difference.^2);
end

function assignment = minimumAssignment(cost)
    n=size(cost,1);
    u=zeros(n+1,1);
    v=u;
    matching=u;
    way=u;

    for row=1:n
        matching(1)=row;
        column=1;
        minimum=Inf(n+1,1);
        used=false(n+1,1);

        while true
            used(column)=true;
            current=matching(column);
            candidates=find(~used(2:end))+1;

            reduced=cost(current,candidates-1)' ...
                -u(current+1)-v(candidates);

            better=reduced<minimum(candidates);
            improved=candidates(better);
            minimum(improved)=reduced(better);
            way(improved)=column;

            [delta,index]=min(minimum(candidates));
            next=candidates(index);
            active=find(used);

            u(matching(active)+1)=u(matching(active)+1)+delta;
            v(active)=v(active)-delta;
            minimum(~used)=minimum(~used)-delta;
            column=next;

            if matching(column)==0
                break
            end
        end

        while column~=1
            previous=way(column);
            matching(column)=matching(previous);
            column=previous;
        end
    end

    assignment=zeros(n,1);

    for j=2:n+1
        assignment(matching(j))=j-1;
    end
end

function e = cleanEnergy(e,reference)
    assert(all(e(:)>=-1e-9*max(reference(:))), ...
        'Projection energy check failed.');

    e=max(e,0);
end

function path = chooseFile(path,message)
    if isfile(path)
        return
    end

    [file,folder]=uigetfile('*.mat',message);
    assert(~isequal(file,0),'No file selected.');
    path=fullfile(folder,file);
end