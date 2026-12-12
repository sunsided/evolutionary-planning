begin_version
3
end_version
begin_metric
1
end_metric
2
begin_variable
var0
-1
3
Atom at(truck, a)
Atom at(truck, b)
Atom at(truck, c)
end_variable
begin_variable
var1
-1
4
Atom at(package, a)
Atom at(package, b)
Atom at(package, c)
Atom in(package, truck)
end_variable
0
begin_state
0
0
end_state
begin_goal
1
1 2
end_goal
6
begin_operator
drive a b
0
1
0 0 0 1
2
end_operator
begin_operator
drive b c
0
1
0 0 1 2
2
end_operator
begin_operator
drive b a
0
1
0 0 1 0
2
end_operator
begin_operator
drive c b
0
1
0 0 2 1
2
end_operator
begin_operator
load package a
1
0 0
1
0 1 0 3
1
end_operator
begin_operator
unload package c
1
0 2
1
0 1 3 2
1
end_operator
0
