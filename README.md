# Undervisited Radar

Ranks the small Roblox games (under 25,000 visits, released within the
last 60 days) most likely to pass 100,000 visits in the next 30 days.
A platform-wide drift estimate first decides whether the week looks
like a no-breakout week (empty answer) and how many picks to return;
candidates are then ordered by a blend of two scorers — a pairwise
ranking model and a ridge regression on added visits — both over
robust trend, growth and staying-power features. Standard library only, deterministic.
