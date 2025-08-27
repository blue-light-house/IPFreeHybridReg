function projectedMatrix = randomProject(inputData, m, activator)
    % randomProject Given an array of input data, projects it randomly
    %onto a specified-dimension subspace
    % Given an n x n_i array of input data, a dimension, and an activator,
    % projects onto the n x m subspace with randomness drawn uniformly from
    % a unit sphere
    % TM 2025-06-20
    
    % Retrieves sizes
    n = size(inputData, 1);
    ni = size(inputData, 2);

    rng('default')


    % Selects which activator to use
    activator = lower(activator);
    if activator == "relu"
        % Generates K and c as Gaussian distributions
        K = randn(ni, m-1);
        c = randn(m-1, 1);

        % Transforms K to the unit sphere
        r = sqrt(sum(K.^2,1));
        K = K./r;
    
        % Transforms c to the unit sphere
        c = c./norm(c);
        
        K;
        size(K);

        projectedMatrix = [max(((K')*(inputData') + c), 0); ones(1,n)];
        projectedMatrix = projectedMatrix';
% Originally, we experimented with a Fourier activator function
% Results were inconclusive and it only worked for specific inputs, so it
% was dropped.

%     elseif activator == "fourier"
%         
% 
%         % Generates K as a Gaussian distribution
% 
%         K = randn(ni, round((m-1)/2));
%         Kf = zeros(ni, size(K,2)*2);
%     
%         % Transforms a(K) via a(x) = [cos(x) sin(x)]
%         for idx = 1:size(K,2)
%             Kf(:,(idx-1)*2+idx) = cos(K(:,idx));
%             Kf(:,(idx-1)*2+idx+1) = sin(K(:,idx));
%         end
%         
%         % Sets c to be a zero vector
%         cf = zeros(size(Kf,2),1);
% 
%         projectedMatrix = [relu(dlarray(inputData*Kf + ones(n,1)*cf')) ones(n,1)];
%         projectedMatrix = extractdata(projectedMatrix);
    else
        % Throws error if invalid activator selection
        ME = MException('BWproject:invalidFormatSelection', 'Invalid activator selection %s.',activator);
        throw(ME)
    end
end