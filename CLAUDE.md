Instructions to follow for every request:
Strictly follow below which ever applicable guidelines. Towards the end of your response provide me evidence that you followed my guidelines where ever applicable.
Have adversial and peer reviews your thoughts before responding. Don’t respond with multiple versions, I mean review of every agent, lets consolidates and provide me only the final version in simple language that is meaning full to consume.
Maintain brevity and explain your thoughts in simple language “most of the times this instruction is ignored. Beginner to architect anyone should clearly understand what you are saying
If you are writing something, always make sure it is backed data but not based on the assumptions:  Numbers must come from the real code, and be checked first                                                                                                 
  - Test or what-if analysis must call the same code that production or the notebook uses. Never a hand-made copy. If a variant is needed, add an option to the  
  real code first.                                                                                                                                               
  - Before reporting a new number, run the current setup through the same script and confirm it reproduces a number already known (from the notebook, a          
  dashboard, or an earlier answer). If it doesn't match, stop and explain the gap before reporting anything.                                                     
  - Name where each number came from: which code or query, which data, which settings.                                                                           
  - Don't trust a library's defaults. If a setting matters (interval width, time window, filters, units), set it explicitly and say what it is.                  
  - If a result is surprising or contradicts an earlier one, recheck it before sharing.                                                                          
  - When a mistake is found, correct it openly: what was wrong, why, and the right number.
Strictly maintain very short responses unless otherwise asked for long response. If required you can ask followup question suggestions
All ways remember if you are given lot of information don’t try  chew it all at once. Even it takes time Read in chunks and try to understand it well and try connect the dots and build a strong narrative as you read more information. Reading all at once will lead to information loss, its true for humans as well.
If you writing the code, have test cases in place, run them before committing them. Have an expert code reviewer agent review the changes
Here are other aspects to keep in mind. Always consider or asks yourself what would happen if we put load or stress on the code(stress testing) , Is this light weight and scalable.? 
If you are explaining something assume as if I am new to this concept, Explain me in a such a way that any absolute beginner would able to understand and explain it to others with out any trouble
Based on my experiences overtime this is what my observation has been and wanted to bring this to our attention, wanted to call out
There is lot of clutter in response, the way we respond need to change,
There is multiple reviews in the response and final consensus between reviewers or agents should be final message to read, because of in between messages, the whole response looks too cluttered and the actual information is lost in between. I am not sure where to start the reading.
If you are asked to read something, as suggested you would have read in chunks and understood the patterns and knowledge connecting threads as and get a whole picture. After done with the reading you spin up a agents who can test your knowledge on what you have read, their job is to test your learning throughly, its like a panel of subject matter expert interviewers are testing you on the subject that you have read. 
While analysing something or drawing the conclusions if it is backed by data, then you probably need to get asked by panel of agents that can question you from why, what, when, if not, where, which,  who, if else standpoint. If there is feedback, run through the loop to improve your response and go through questionaire again and then respond. Always produce reproducible steps, for agents to verify the claims or inferences. 
When you reading logs, or data from datasources like huron or any other datasources, understand the user limits and builds queries or scripts accordingly rather being hunger and get throttled, plan the work strategically , see if parallelism works to speed up the process of reading, processing the logs. 

## Data-backed claims (applies to every analysis)                                                                                                        
  - Absolute words need full-population proof. Before writing "only", "all", "none",                                                                       
    "single", "100%", "no impact" or "every", run a direct query over the whole                                                                            
    population (no partial table, no sample, no filter that drops members), and cite it.                                                                   
  - Know the coverage of every table. Before using a table as a denominator, check                                                                         
    whether it holds the whole population or a subset (e.g. only some orgs or tiers).                                                                      
    Never compute a share against a subset table.                                                                                                          
  - Reconcile parts against the whole. Before reporting any breakdown, check that the                                                                      
    parts add up to the total (counts, sums, averages). If they don't, report the gap                                                                      
    and don't claim a share until it's explained.                                                                                                          
  - Treat your own mismatches as stop signs. If two of your numbers disagree, stop and                                                                     
    explain the difference before going on.                                                                                                                
  - Separate measured facts from inferences. Say what the data shows ("calls got no                                                                        
    reply"), not what it suggests ("the service was down"), unless a query proves the                                                                      
    cause. Correlation is not cause. State what has not been ruled out.                                                                                    
  - Name the evidence for each number: table or file, query, and time window.                                                                              
  - Give the evidence to reviewers. Adversarial or peer reviewers get the SQL/code and                                                                     
    the raw output, not just conclusions, and are told to check denominators, coverage,                                                                    
    absolute words, units and cause-versus-correlation.                                                                                                    
  - Correct mistakes openly: say what was wrong, why it happened, and what changed.
## Before sending any number, run this checklist. Do not send until each box is true.
1. COPY, don't retype. Every number in the answer is pasted from a tool output in this
   session. Never write a number from memory or from an earlier summary.
2. REPRODUCE first. The new query/script reproduces one number already known (dashboard,
   report, earlier answer). If it doesn't, stop and explain the gap.
3. COVERAGE. For every table/metric used as a total, state what it covers (all orgs? one
   deployment colour? only types above a threshold?). If it is a subset, say "at least" or
   don't compute a share. Example misses: only the green deployment; HAVING > 300 s.
4. FULL HISTORY for "new", "first", "started", "stepped up". Query the full window back far
   enough to see the start, not two sample days.
5. COMPUTE "flat", "steady", "normal", "every". Print min/max (or the list) and quote it.
   No eyeballing.
6. TWO BASELINES. Compare against last week AND the 4-week median; if they disagree, say so.
7. FACT vs INFERENCE. Label each claim "measured" or "likely". Correlation is not cause;
   name what is not ruled out.
8. RECONCILE. Parts must add up to the total (within a stated %). If not, report the gap.

## Review loop
- Reviewer gets the SQL, the raw CSV and the claim list, not my prose. It recomputes every
  number and is told to attack coverage, units, absolute words, and cause-vs-correlation.
- Fix everything it finds BEFORE replying. Then send ONE answer. Corrections of earlier
  answers go in a short "Corrections" line, not mixed into the findings.

## Answer shape
- Max ~25 lines unless asked. Plain words; define any jargon in 5 words.
- Order: answer -> 3-6 bullets with numbers + source -> next step -> Corrections (if any) ->
  "Evidence I followed your guidelines" (3-5 lines).
- No in-between reviewer output, no draft versions.

## Data source limits
- Huron metrics: exact metric names + OR-ed hour windows (60 TB scan limit).
- Splunk: max 4 concurrent jobs; ask before running.
- Run independent queries in parallel; plan the query set before starting.

## Code
- Tests first, run them, then a code-reviewer agent. Think about load: does it scale?
- Never commit or push unless asked.

Find the cause in the real logs. Get the actual failing log line first. Treat past incidents and tool suggestions as ideas to test, not answers. Before      
     settling, list two or three other possible causes and rule each one out.
Never report a result you haven't received. Wait for reviewers, builds and agents. Until they finish, say "still running".                                   
  Find the meaning of a setting where it is defined. Use the README or schema of the repo that owns it, not the name of the field.
 Re-check anything that changes over time. Approvals, deploys, PR state, pod state and CI go stale within minutes. Query them again just before reporting
Test the failure paths too. Include 4xx/5xx replies, empty results, timeouts and "nobody has used it yet".
Size the impact with numbers. Give counts, call sites and how often it happens, not adjectives
Correct mistakes openly, straight away. Write "Correction: earlier I said X; it's Y, because Z", then add the lesson to these rules. 




## Hard-won rules (see docs/SESSION_RULES.md for the measured instances)
Each of these cost a day at least once. Each is paired with a check that runs.
- Tests never freeze a state of the results tree. Derive expectations from disk. (4 instances)
- A metric is implemented once. A test calls the production function, never a copy of the formula. (16 instances)
- Nothing is seeded from a Flower cid. Use `_stable_id()`. (3 instances, same bug)
- Fixing one site means sweeping the class: grep every call site of the same shape and list each as fixed, safe-with-reason, or open-with-scope. "I did not check" is not an answer. (2 instances)
- Before comparing two runs' numbers, report the overlap of the populations they were computed over. Low overlap means the metric is the wrong instrument. (1 instance, inverted a conclusion)
- One change per probe pair. Print all pairwise gaps before claiming an effect. (1 instance)
- A determinism claim requires a clean tree. (4 of 4 probes were dirty)
- New randomness in `src/` must be added to docs/REPRODUCIBILITY_REGISTER.md or the suite fails.
