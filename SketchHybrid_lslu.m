function [X, info] = SketchHybrid_lslu(A, b, Sone, Stwo, varargin)
%IRhybrid_lslu Hybrid version of LSLU algorithm
%
% options  = IRhybrid_lslu('defaults')
% [X,info] = IRhybrid_lslu(A,b)
% [X,info] = IRhybrid_lslu(A,b,K)
% [X,info] = IRhybrid_lslu(A,b,options)
% [X,info] = IRhybrid_lslu(A,b,K,options)
%
% SketchHybrid_lslu is a hybrid iterative regularization method used for 
% solving large-scale, ill-posed inverse problems of the form:
%               b = A*x + noise .
% The method combines LSLU iteration (iterative regularization method) 
% with a Tikhonov regularization method to stabilize the semiconvergence
% behavior that is characteristic of many iterative solvers applied to
% ill-posed problems.
%
% With 'defaults' as input returns the default options.  Otherwise outputs
% the iterates specified in K, using max(K) as MaxIter, and using all other
% default options.  With options as input: uses the user-specified options
% and all the other default options.
%
% This method has been modified from the original by the members of the
% 2025 Model Meets Data REU at Emory University. This version utilizes a
% randomized sketching matrix as input to solve the least-squares problem.
% The intention is that this technique will help reduce the double-descent
% phenomenon while preserving accuracy elsewhere.
%
% TM 2025-08-27
%
% Inputs:
%  A : either (a) a full or sparse matrix
%             (b) a matrix object that performs the matrix*vector operation
%             (c) user-defined function handle
%  b : right-hand side vector
%  Sone : first random sketching matrix
%  Stwo : second random sketching matrix
%  K : (optional) integer vector that specifies which iterates are returned
%      in X; the maximum number of iterations is assumed to be max(K)
%      [ positive integer | vector of positive components ]
%  options : structure with the following fields (optional)
%      x0         - initial guess for the iterations; default = zero vector
%                   [ array | {'none'} ]
%      x_true     - true solution; allows us to returns error norms with
%                   respect to x_true at each iteration
%                   [ array | {'none'} ]
%      RegParam   - a value or a method to find the regularization
%                   parameter for the projected problems: 
%                   [  non-neg. scalar | {'wgcv'} | 'gcv' | 'modgcv' ]
%                   This also determines which stopping rule is used
%                   If 'gcv', 'wgcv' or 'modgcv' is chosen, the iteration is
%                     stopped when the GCV function minimum stabilizes or
%                     increases within a certain window of iterations (see
%                     'stopGCV', 'FlatTol' and 'MinTol').
%      stopGCV    - stopping criterion for the iterations when GCV is used
%                   [ 'GCVvalues' | {'resflat'} ]
%      resflatTol - tolerace for the stabilization of the residual
%                   (to be used if stopGCV is 'resflat')
%                   [ {0.05} | non-negative scalar ]
%      GCVflatTol - tolerance for detecting flatness (stabilization)
%                   in the GCV function as a stopping criterion
%                   [ {10^-6} | non-negative scalar ]
%      GCVminTol  - window of iterations - if the GCV minimum continues
%                   to increase over this window, then the iterations are
%                   stopped:
%                   [ {3} | positive integer ]
%      GCVweight  - weight to be used if RegParam is 'wgcv'
%                   [ 'adapt' | non-negative scalar ]
%      MaxIter    - maximum number of iterations
%                   [ {'none'} | positive integer ]
%      RegMatrix  - priorconditioner for the iterations, only accepting
%                   identity.
%      DecompOut  - returns the LSLU decomposition to the user
%                   [ 'on' | {'off'} ]
%      IterBar    - shows the progress of the iterations
%                   [ {'on'} | 'off' ]
%      NoStop     - specifies whether the iterations should proceed
%                   after a stopping criterion is satisfied
%                   [ 'on' | {'off'} ]
%      ComputeNorms  - specifies whether the relative residual and the solution
%                   norms should be computed explicitely
%                    [ {'on'} | 'off' ]
% Note: the options structure can be created using the function IRset. 
%
% Outputs:
%   X : computed solutions, stored column-wise (at the iterations listed in K)
%   info: structure with the following fields:
%      its      - number of the last computed iteration
%      saved_iterations - iteration numbers of iterates stored in X s
%      StopFlag - string that describes the output/stopping condition:
%                   * Flat GCV curve 
%                   * Minimum of GCV function (within window of MinTol its)
%                   * Performed max number of iterations
%                   * Breakdown of the generalized Hessenberg algorithm
%      StopReg  - structure with the following fields:
%                   * X: solution satisfying the stopping criterion
%                   * It: iteration satisfying the stopping criterion
%                   * RegP: regularization parameter at the iteration satisfying 
%                     the stopping crierion
%                   * Xnrm: norm of the solution satisfying satisfying the
%                     stopping criterion 
%                   * Rnrm: relative residual norm at the iteration
%                     satisfying the stopping criterion
%                   * Enrm: relative error norm at the iteration
%                     satisfying the stopping criterion (requires x_true)
%      Xnrm     - solution norms at each iteration
%      Rnrm     - relative residual norms at each iteration
%      Enrm     - relative error norms at each iteration (requires x_true)
%      RegP     - sequence of the regularization parameters
%      GCValues - GCV function evaluated at minimum point at each
%                 iteration (if RegParam is 'gcv', 'wgcv', 'modgcv')
%      V        - linearly independent basis vectors for the solution space
%      U        - linearly independent basis vectors for the measurement space
%      W        - MALENA: CHECK PROPS matrix computed by LSLU
%      T        - MALENA: CHECK PROPS matrix computed by LSLU
%
% See also: IRcgls, IRhybrid_fgmres, IRhybrid_gmres, IRget, IRset

% Silvia Gazzola, University of Bath
% Per Christian Hansen, Technical University of Denmark
% James G. Nagy, Emory University
% April, 2018.
% Malena Sabaté Landman, Emory University 
% June, 2025.

% Drawn from:
% Sabaté Landman, M., Brown, A.N., Chung, J. et al. Randomized and inner-
% product free Krylov methods for large-scale inverse problems. Numer Algor
% (2025). https://doi.org/10.1007/s11075-025-02167-w

% with permission.

% This file is part of the IR Tools package and is distributed under the 
% 3-Clause BSD License. A separate license file should be provided as part 
% of the package.

% Initialization
defaultopt = struct('x0', 'none', 'MaxIter', 100 ,...
    'x_true', 'none', 'NoStop','off', 'IterBar', 'on',...
    'RegParam','wgcv',...
    'RegMatrix', 'Identity', 'GCVweight', 'adapt',...
    'GCVflatTol', 10^-6, 'GCVminTol', 3,...
    'stopGCV', 'GCVvalues', 'resflatTol', 0.05, 'discrflatTol', 0.9,...
    'RegParam0', 1, 'DecompOut', 'off','ComputeNorms', 'on');

if nargin == 0
    error('Not enough input arguments')
elseif nargin == 1 
    % If input is 'defaults,' return the default options in X
    if nargout <= 1 && isequal(A,'defaults')
        X = defaultopt;
        return;
    else
        error('Not enough input arguments')
    end
end

defaultopt.restart = 'off';
defaultopt.verbosity = 'on';

% Check for acceptable number of optional input arguments
switch length(varargin)
    case 0 
        K = []; options = [];
    case 1
        if isa(varargin{1}, 'double')
            K = varargin{1}; options = [];
        else
            % no matter the order of appearance
            K = []; options = varargin{1};
        end
    case 2
        if isa(varargin{1}, 'double')
            K = varargin{1}; options = varargin{2};
        else
            % again, no matter the order of appearance
            K = varargin{2}; options = varargin{1};
        end
        if isfield(options, 'MaxIter') && ~isempty(options.MaxIter) && (~isempty(K) && options.MaxIter ~= max(K))
            warning('The value of MaxIter is discarded; the maximum value in K is taken as MaxIter')
        end 
    otherwise
        error('Too many input parameters')
end

if isempty(options)
    options = defaultopt;
end

options = IRset(defaultopt, options);

MaxIter    = IRget(options, 'MaxIter',    [], 'fast');
RegParam   = IRget(options, 'RegParam',   [], 'fast');
x_true     = IRget(options, 'x_true',     [], 'fast');
NoStop     = IRget(options, 'NoStop',     [], 'fast');
IterBar    = IRget(options, 'IterBar',    [], 'fast');
L          = IRget(options, 'RegMatrix',  [], 'fast');
stopGCV    = IRget(options, 'stopGCV',    [], 'fast');
resdegflat = IRget(options, 'resflatTol', [], 'fast');
degflat    = IRget(options, 'GCVflatTol', [], 'fast');
mintol     = IRget(options, 'GCVminTol',  [], 'fast');
RegParamk  = IRget(options, 'RegParam0',  [], 'fast');
restart    = IRget(options, 'restart',    [], 'fast');
verbose    = IRget(options, 'verbosity',  [], 'fast');
DecompOut  = IRget(options, 'DecompOut', [], 'fast');
ComputeNorms    = IRget(options, 'ComputeNorms', [], 'fast');

verbose = strcmp(verbose, 'on');

% setting K
if isempty(K)
    K = MaxIter;
end
% sorting the iterations (in case they are shuffled in input)
K = K(:); K = sort(K,'ascend'); K = unique(K);
if ~((isreal(K) && (all(K > 0)) && all(K == floor(K))))
    error('K must be a vector of positive real integers')
end
if K(end) ~= MaxIter
    MaxIter = K(end);    
end
% note that there is no control on K, as it does not go through IRset

% Catch non-allowed options
if (strcmp(RegParam,'discrep') || strcmp(RegParam,'discrepit')) 
    error('The discrepancy principle cannot be used with (hybrid) hLSLU')
end
if (isnumeric(L) || ischar(L)) && ~strcmp(L,'identity')
    error('At the moment, h-LSLU does not  accept a regularization matrix')
end

StopIt = MaxIter;

restart = strcmp(restart, 'on');
if restart
    ktotcount  = IRget(options, 'ktotcount', [],'fast');
    TotIterMax = IRget(options, 'TotIterMax',[],'fast');
    if strcmp(TotIterMax, 'none') || TotIterMax < MaxIter
        TotIterMax = MaxIter;
    end
    if strcmp(ktotcount, 'none')
        error('the total iteration counter must be assigned')
    end
    Ktot = IRget(options, 'Ktot', [], 'fast');
    % no checks on Ktot, it should be given from IRrestart
end

d = Atransp_times_vec(A, b);
n = length(d);
m = length(b);

% setting x0
x0 = IRget(options, 'x0', [], 'fast');
if strcmp(x0,'none')
    x0 = zeros(n,1);
    r = b(:); %% check!!
else
    try
        Ax0 = A_times_vec(A, x0);
        r = b(:) - Ax0;
    catch
        error('Check the length of x0')
    end
end
x = x0;

% Output warning if we are computing norms for testing purposes 
if strcmp(ComputeNorms,'on')
    warning('The option ComputeNorms is {on} so norms are computed for monitoring the relative residual norm' )
    nrmb = norm(b(:));
end

% means no true solution
notrue = strcmp(x_true,'none');
% means we do not want to stop when the stopping criterion is satisfied
NoStop = strcmp(NoStop,'on');

% assessing if we want inner Tikhonov regularization
if strcmp(RegParam,'off')
    RegParam = 0;
end

% Declare matrices.
X                = zeros(n,length(K));
Xnrm             = zeros(max(K),1);
Rnrm             = zeros(max(K),1);
RegParamVect     = zeros(max(K),1);
V                = zeros(n, max(K));
t_vec            = zeros(max(K)+1,1);
T                = zeros(max(K)+1,max(K));
h_vec            = zeros(max(K),1);
H                = zeros(max(K)+1,max(K));
rhs              = zeros(max(K)+1,1); % projected right-hand side

if restart
    saved_iterations = zeros(1, length(Ktot));
else
    saved_iterations = zeros(1, length(K));
end
GCV   = zeros(max(K),1);
warningGCV          = 0;

%%% LSLU specific initialization
p = (1:m)';     % indeces for solution space
p2 = (1:n)';    % indeces for image space

if notrue
    errornorms = false;
else
    warning('Norms are computed for monitoring the relative error norm' )
    errornorms = true;
    Enrm       = zeros(max(K),1);
    nrmtrue = norm(x_true(:));
    BestReg.RegP = [];
    BestReg.It = [];
    BestReg.X =[];
    BestReg.Enrm = [];
    BestReg.Xnrm = [];
    BestReg.Rnrm = [];
    BestEnrm = 1e10;
end

% Main Code Begins Here
u = r;
[~,i0] = max(abs(u));
beta = r(i0);
U(:,1) = u/beta;
rhs(1) = beta;

% Swap p(1) and p(i0)
p([1 i0]) = p([i0 1]);

% Iterate
noIterBar = strcmp(IterBar,{'off'});
if ~noIterBar
    h_wait = waitbar(0, 'Running iterations, please wait ...');
end
j = 0;


% ===================================================================================================================================
% START OF MAIN LOOP


for k=1:MaxIter
    if ~noIterBar
        waitbar(k/MaxIter, h_wait)
    end
    if restart, ktotcount = ktotcount + 1; end

    %%%%%%%%% UPDATE basis for the solution space
    w = Atransp_times_vec(A, U(:,k));

    for jj = 1:k-1
        t_vec(jj) = w(p2(jj));
        w = w - t_vec(jj) * V(:,jj);
    end
    if k <= min(m-1,n)
        s2 = p2(k:n);
        up2 = w(s2);
        [~,pi02] = max(abs(up2));
        % alpha could be 0
        alpha = up2(pi02);
        if abs(alpha) > eps
            V(:,k) = w/alpha;
            T(1:k+1,k) = [t_vec(1:k); alpha];

            % Pivoting: swaps p2(k) and p2(pi02+k-1)
            p2([k pi02+k-1]) = p2([pi02+k-1 k]);

            %%%%%%%%% UPDATE basis for the measurement space
            u = V(:,k);
            u = A_times_vec(A, u);
            for jj = 1:k
                h_vec(jj) = u(p(jj));
                u = u - h_vec(jj)* U(:,jj);
            end

            s = p(k+1:m);
            up = u(s);
            [~,pi0] = max(abs(up));
            beta = up(pi0);
            if abs(beta) > eps
                U(:,k+1) = u/beta;
                rhsk = rhs(1:k+1); % current projected rhs
                H(1:k+1,k) = [h_vec(1:k); beta];

                % Pivoting: Swaps p(k+1) and p(i0)
                i0 = pi0 + k;
                p([k+1 i0]) = p([i0 k+1]);
            end
        end
    end
    if k == min(m-1,n)  || abs(alpha) <= eps || abs(beta) <= eps 
    %%%%if k == m-1  || abs(alpha) <= eps || abs(beta) <= eps
        k=k-1;
        if verbose
            disp('Modified Hessemberg breaks down')
        end
        H = H(1:k+1,1:k);
        V = V(:,1:k);
        U = U(:,1:k+1);
        X(:,j+1) = x;
        X = X(:,1:j+1);
        if restart
            saved_iterations(j+1) = ktotcount-1;
        else
            saved_iterations(j+1) = k-1;
        end
        saved_iterations = saved_iterations(1:j+1);
        if k>1
            Xnrm    = Xnrm(1:k-1);
            Rnrm    = Rnrm(1:k-1);
            RegParamVect    = RegParamVect(1:k-1);
            if errornorms, Enrm = Enrm(1:k-1); end
        end
        % stop because the Hessenberg matrix is (numerically) singular
        % No chioce: even if NoStop is 'on'...we simpy cannot compute the solution, anymore
        if StopIt == MaxIter
            StopFlag = 'Breakdown of the modified Hessenberg algorithm';
            StopReg.X = x;
            StopReg.It = k-1;
            StopReg.RegP = RegParamk;
            if k > 1
                StopReg.Xnrm = Xnrm(k-1);
                if strcmp(ComputeNorms,'on'); StopReg.Rnrm = Rnrm(k-1); end
                if errornorms, StopReg.Enrm = Enrm(k-1); end
            end
        end
        break
    end
    Hk = H(1:k+1,1:k);
    [Uk, Sk, Vk] = svd(Hk);
    if k==1
        Sk = Sk(1,1);
    else
        Sk = diag(Sk);
    end
    rhskhat = Uk'*rhsk;

    % if tik

    if isscalar(RegParam)
        RegParamk = RegParam;
        RegParamVect(k) = RegParamk;
    elseif strcmp(RegParam,'wgcv')
        if k>1
            mt = size(A,1);
            % Different from the omega computed for LSQR
            omega = (k+1)/mt;
            RegParamk = fminbnd('TikGCV', 0, Sk(1), [], rhskhat, Sk, omega);
            RegParamVect(k) = RegParamk;
            % Note that this corresponds to the approximated GCV 
            GCValk = GCVstopfun(RegParamk, Uk(1,:)', Sk, beta, m, n);
            GCV(k) = GCValk;
        else
            RegParamk = 0; GCValk = 0;
            RegParamVect(k) = RegParamk; GCV(k) = GCValk;
        end
    elseif strcmp(RegParam,'gcv')
        omega = 1;
        RegParamk = fminbnd('TikGCV', 0, Sk(1), [], rhskhat, Sk, omega);
        RegParamVect(k) = RegParamk;
        % Note that this corresponds to the approximated GCV 
        GCValk = GCVstopfun(RegParamk, Uk(1,:)', Sk, beta, m, n);
        GCV(k) = GCValk;
    elseif strcmp(RegParam,'modgcv')
        RegParamk = fminbnd('TikGCV', 0, Sk(1), [], rhskhat, Sk, m);
        RegParamVect(k) = RegParamk;
        % Note that this corresponds to the approximated GCV 
        GCValk = GCVstopfun(RegParamk, Uk(1,:)', Sk, beta, m, n);
        GCV(k) = GCValk;
    elseif strcmp(RegParam, 'optimal')
        optfun = @(l)TikOptimal(l, x_true, x0,Vk,Sk,rhskhat,V,k);
        fminOptions = optimoptions('fmincon','Display','off'); % disables verbose output
        RegParamk = fmincon(optfun,0,[],[],[],[],0,.1,[],fminOptions);
        RegParamVect(k) = RegParamk;
    else
        error('Invalid parameter choice method')
    end

    % REPLACEMENT, EASY WAY
    r0 = b - A*x0;

    S2R0 = Stwo*r0;
    S2ALk = Stwo*A*V(:,k);
    LAMS1Lk = RegParamk*Sone*V(:,k);
    ZEROVEC = zeros(size(Sone,1),1);


    y1 = [S2ALk; LAMS1Lk]\[S2R0;ZEROVEC]; % h is k+1 x k

    y = Vk * y1;
    d = V(:,1:k)*y;
    x = x0 + d;
    x = x(:,k);


   
    % Compute norms
    if strcmp(ComputeNorms,'on'); Rnrm(k) = norm(rhsk - Hk*y)/nrmb; Xnrm(k) = norm(x(:)); end
    if errornorms
        Enrm(k) = norm(x_true(:) - x(:))/nrmtrue;
        if Enrm(k)<BestEnrm
            BestReg.RegP = RegParamk;
            BestReg.It = k;
            BestReg.X = x;
            BestEnrm = Enrm(k);
            BestReg.Enrm = BestEnrm;
            BestReg.Xnrm = Xnrm(k);
            BestReg.Rnrm = Rnrm(k);
        end
    end
    AlreadySaved = 0;
    if any(k==K)
        j = j+1;
        X(:,j) = x;
        saved_iterations(j) = k;
        % this is used to save the last iteration, in the case
        % K = MaxIterIn
        % (when performing restarts, and the inner stopping criterion is not satisfied)
        if restart, saved_iterations(j) = ktotcount; end
        AlreadySaved = 1;
    end
    if restart % else %
        if any(ktotcount == Ktot) && ~ AlreadySaved
            j = j+1;
            X(:,j) = x;
            saved_iterations(j) = ktotcount;
            AlreadySaved = 1;
        end
        if ktotcount == TotIterMax
            if ~ AlreadySaved
                j = j+1;
                saved_iterations(j) = ktotcount;
                X(:,j) = x;
            end
            StopIt = k;
            StopReg.X = x;
            StopReg.It = k;
            StopReg.RegP = RegParamk;
            StopReg.Xnrm = Xnrm(k); 
            if strcmp(ComputeNorms,'on'); StopReg.Rnrm = Rnrm(k); end
            if errornorms
                Enrm = Enrm(1:k);
                StopReg.Enrm = Enrm(k);
            end
            Xnrm    = Xnrm(1:k);
            if strcmp(ComputeNorms,'on'); Rnrm    = Rnrm(1:k); end
            RegParamVect    = RegParamVect(1:k);
            V = V(:,1:k);
            H = H(1:k+1,1:k);
            U = U(:,1:k+1);
            X = X(:,1:j);
            saved_iterations = saved_iterations(1:j);
            if verbose
                disp('reached maximum number of iterations')
            end
            StopFlag = 'reached maximum number of iterations';
            break
        end
    end
    % update parameters, check stopping criteria


    if strcmp(RegParam,'wgcv') || strcmp(RegParam,'gcv') || strcmp(RegParam,'modgcv')
        if k > 1
            if StopIt == MaxIter % the method has not stopped, yet
                if strcmpi(stopGCV, 'GCVvalues')
                    if abs((GCV(k)-GCV(k-1)))/GCV(2) < degflat && StopIt == MaxIter
                        % the method has not stopped, yet
                        if verbose
                            disp('The stopping criterion for GCV principle is satisfied')
                        end
                        % stop because the GCV curve is too flat
                        StopFlag = 'GCV curve too flat';
                        if ~AlreadySaved && ~ NoStop
                            j = j+1;
                            X(:,j) = x;
                            if restart
                                saved_iterations(j) = ktotcount;
                            else
                                saved_iterations(j) = k;
                            end
                            AlreadySaved = 1;
                        end
                        StopIt = k;
                        StopReg.X = x;
                        StopReg.It = k;
                        StopReg.RegP = RegParamk;
                        if strcmp(ComputeNorms,'on'); StopReg.Xnrm = Xnrm(k); StopReg.Rnrm = Rnrm(k); end
                        if errornorms, StopReg.Enrm = Enrm(k); end
                        if ~ NoStop
                            Xnrm    = Xnrm(1:k);
                            if strcmp(ComputeNorms,'on'); Rnrm = Rnrm(1:k); end
                            RegParamVect    = RegParamVect(1:k);
                            V = V(:,1:k);
                            H = H(1:k+1,1:k);
                            U = U(:,1:k+1);
                            if errornorms, Enrm = Enrm(1:k); end
                            X = X(:,1:j);
                            saved_iterations = saved_iterations(1:j);
                            % stop because the GCV stopping criterion is satisfied
                            break
                        end
                    elseif GCV(k-1) < GCV(k) && ~ warningGCV && StopIt == MaxIter % Potential minimum reached.
                        warningGCV = 1;
                        % Save data just in case.
                        x_save = x;
                        k_save = k; % for computing the GCV stopping criterion
                        j_save = j;
                        AlreadySaved_save = AlreadySaved;
                        RegParamk_save = RegParamk;
                        if restart, ktotcount_save = ktotcount; end
                    elseif warningGCV && k > min(k_save + mintol, MaxIter) && StopIt == MaxIter % Passed window
                        if GCV(k_save) < GCV(k_save+1:min(k_save + mintol, MaxIter))
                            if verbose
                                disp('The stopping criterion for GCV principle is satisfied')
                            end
                            StopFlag = 'increasing GCV minima';
                            StopIt = k_save;
                            StopReg.It = k_save;
                            StopReg.X = x_save;
                            StopReg.RegP = RegParamk_save;
                            if strcmp(ComputeNorms,'on'); StopReg.Xnrm = Xnrm(k_save); StopReg.Rnrm = Rnrm(k_save); end
                            if errornorms
                                StopReg.Enrm = Enrm(k_save);
                            end
                            if ~ NoStop
                                j = j_save;
                                saved_iterations = saved_iterations(1:j);
                                X = X(:,1:j);
                                if ~AlreadySaved_save
                                    j = j+1;
                                    X(:,j) = x_save;
                                    if restart
                                        saved_iterations(j) = ktotcount_save;
                                    else
                                        saved_iterations(j) = k_save;
                                    end
                                end
                                if strcmp(ComputeNorms,'on'); Xnrm = Xnrm(1:k_save); Rnrm = Rnrm(1:k_save); end
                                RegParamVect    = RegParamVect(1:k_save);
                                V = V(:,1:k_save);
                                H = H(1:k_save+1,1:k_save);
                                U = U(:,1:k_save+1);
                                if errornorms
                                    Enrm = Enrm(1:k_save);
                                    if BestReg.It > k_save
                                        [BestReg.Enrm, BestReg.It] = min(Enrm);
                                        BestReg.RegP = RegParamVect(BestReg.It);
                                        if strcmp(ComputeNorms,'on'); BestReg.Xnrm = Xnrm(BestReg.It); BestReg.Rnrm = Rnrm(BestReg.It); end
                                        % recompute the best solution again
                                        ktemp = BestReg.It;
                                        Btemp = H(1:ktemp+1,1:ktemp);
                                        Vtemp = V(:,1:ktemp);
                                        rhsk = rhs(1:ktemp+1);
                                        [Uk, Sk, Vk] = svd(Btemp);
                                        if ktemp==1
                                            Sk = Sk(1,1);
                                        else
                                            Sk = diag(Sk);
                                        end
                                        rhskhat = Uk'*rhsk;

                                        Dk = Sk.^2 + RegParamk^2;
                                        rhskhat = Sk .* rhskhat(1:ktemp);
                                        yhat = rhskhat(1:ktemp)./Dk;
                                        y = Vk * yhat;

                                        dtemp = Vtemp*y;
                                        xtemp = x0 + dtemp;
                                        BestReg.X = xtemp;
                                    end
                                end
                                X = X(:,1:j);
                                saved_iterations = saved_iterations(1:j);
                                if restart, ktotcount = ktotcount_save; end
                                % stop because the GCV stopping criterion is satisfied
                                break
                            end
                        else
                            warningGCV = 0;
                        end
                    end

                elseif strcmpi(stopGCV, 'resflat')
                    if abs((Rnrm(k)-Rnrm(k-1)))/Rnrm(k-1) < resdegflat && ...
                            Rnrm(k) == min(Rnrm(1:k)) && StopIt == MaxIter
                        if verbose
                            disp('The stopping criterion for GCV principle is satisfied')
                        end
                        % stop because discrepancy (i.e., residual for the
                        % regularized problem) stabilizes
                        StopFlag = 'the residual norm stabilizes';
                        if ~AlreadySaved && ~NoStop
                            j = j+1;
                            X(:,j) = x;
                            if restart
                                saved_iterations(j) = ktotcount;
                            else
                                saved_iterations(j) = k;
                            end
                            AlreadySaved = 1;
                        end
                        StopIt = k;
                        StopReg.X = x;
                        StopReg.It = k;
                        StopReg.RegP = RegParamk;
                        if strcmp(ComputeNorms,'on');  StopReg.Xnrm = Xnrm(k); StopReg.Rnrm = Rnrm(k); end
                        if errornorms, StopReg.Enrm = Enrm(k); end
                        if ~ NoStop
                            Xnrm    = Xnrm(1:k);
                            Rnrm    = Rnrm(1:k);
                            RegParamVect    = RegParamVect(1:k);
                            V = V(:,1:k);
                            H = H(1:k+1,1:k);
                            U = U(:,1:k+1);
                            if errornorms, Enrm = Enrm(1:k); end
                            X = X(:,1:j);
                            saved_iterations = saved_iterations(1:j);
                            break
                        end
                    end
                end
            end
        end
    
    elseif isscalar(RegParam)
        % Purely iterative method case.
        if k>1
            if abs((Rnrm(k)-Rnrm(k-1)))/Rnrm(k-1) < resdegflat && ...
                    Rnrm(k) == min(Rnrm(1:k)) && StopIt == MaxIter
                if verbose
                    disp('The stopping criterion for fgmres is satisfied')
                end
                % Stop because the residual stabilizes.
                StopFlag = 'The residual norm stabilizes';
                if ~AlreadySaved && ~NoStop
                    j = j+1;
                    X(:,j) = x;
                    if restart
                        saved_iterations(j) = ktotcount;
                    else
                        saved_iterations(j) = k;
                    end
                    AlreadySaved = 1;
                end
                StopIt = k;
                StopReg.RegP = RegParamk;
                if strcmp(ComputeNorms,'on');  StopReg.It = k; StopReg.X = x; end
                if errornorms, StopReg.Enrm = Enrm(k); end
                if ~ NoStop
                    if strcmp(ComputeNorms,'on'); Xnrm = Xnrm(1:k); Rnrm = Rnrm(1:k); end
                    RegParamVect = RegParamVect(1:k);
                    H = H(1:k+1,1:k);
                    U = U(:,1:k);
                    V = V(:,1:k+1);
                    if errornorms, Enrm = Enrm(1:k); end
                    X = X(:,1:j);
                    saved_iterations = saved_iterations(1:j);
                    break
                end
            end
        end
    end
    
end


% ===================================================================================================================================
% END OF MAIN LOOP


if k == MaxIter
    if StopIt == MaxIter
        % Stop because max number of iterations reached
        if verbose
            disp('Reached maximum number of iterations')
        end
        StopFlag = 'reached maximum number of iterations';
        if ~AlreadySaved
            j = j+1;
            X(:,j) = x;
            if restart
                saved_iterations(j) = ktotcount;
            else
                saved_iterations(j) = k;
            end
        end
        StopReg.X = x;
        StopReg.It = k;
        StopReg.RegP = RegParamk;
        if strcmp(ComputeNorms,'on'); StopReg.Xnrm = Xnrm(k); StopReg.Rnrm = Rnrm(k); end
        if errornorms, StopReg.Enrm = Enrm(k); end
        if strcmp(ComputeNorms,'on'); Xnrm = Xnrm(1:k); Rnrm = Rnrm(1:k); end
        RegParamVect    = RegParamVect(1:k);
        V = V(:,1:k);
        H = H(1:k+1,1:k);
        U = U(:,1:k+1);
        if errornorms, Enrm = Enrm(1:k); end
        X = X(:,1:j);
        saved_iterations = saved_iterations(1:j);
    end 
end
if ~noIterBar, close(h_wait), end
if nargout==2
  if NoStop
      info.its = k;
  else
      info.its = StopIt;
  end
  info.saved_iterations = saved_iterations(1:j);
  info.StopReg = StopReg;
  info.StopFlag = StopFlag;
  if errornorms
    info.Enrm = Enrm;
    info.BestReg = BestReg;
  end
  if strcmp(ComputeNorms,'on'); info.Xnrm = Xnrm; info.Rnrm = Rnrm; end
  info.RegP = RegParamVect;
  if strcmp(RegParam,'wgcv') || strcmp(RegParam,'gcv') || strcmp(RegParam,'modgcv')
    info.GCValues = GCV(1:k);
  end
  if strcmp(DecompOut,'on')
      info.V = V;
      info.U = U;
      info.H = H;
      info.P_V = p2;
      info.P_U = p;
  end
  if restart
      info.ktotcount = ktotcount;
  end
end

