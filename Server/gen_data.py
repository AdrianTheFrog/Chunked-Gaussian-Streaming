import argparse
import os

parser = argparse.ArgumentParser("gen_data")
parser.add_argument("--input", help="pth file input path (defualt model_latest.pth)", type=str, default="model_latest.pth", nargs="?")
parser.add_argument("--output", help="output directory", type=str, default="", nargs="?")
parser.add_argument("--to_level", help="for full traverse, what level to stop at (default 20)", type=int, default=20, nargs="?")
parser.add_argument("-f", help="full traverse, don't process model into chunks", action="store_true")
parser.add_argument("-o", help="overwrite files in output", action="store_true")
parser.add_argument("-nt", help="no tree, return all gaussians in ply", action="store_true")
parser.add_argument("-q", help="quality level, gaussian 'surface area' threshold",  type=float, default=.0005, nargs="?")
args = parser.parse_args()

outputPath = os.path.abspath(args.output)
if not os.path.isdir(outputPath):
    os.mkdir(outputPath)
contents = os.listdir(outputPath)
path = "output"
if not args.o:
    i=1
    while path in contents:
        path = "output"+str(i)
        i += 1
outputPath = outputPath+"/"+path
print("outputting to:",outputPath)
assert(not os.path.isfile(outputPath))
if not os.path.isdir(outputPath):
    os.mkdir(outputPath)

inputPath = os.path.abspath(args.input)
if os.path.isdir(inputPath):
   inputPath += "/model_latest.pth"
print("reading from:",inputPath)
assert(os.path.isfile(inputPath))

import torch
import numpy as np
model = torch.load(inputPath,map_location=torch.device("cpu"))
if 'state_dict' in model:
    model = model['state_dict']

num_vertices = model['gaussian.xyz'].size()[0]
full = None

linScale = torch.exp(model['gaussian.scaling'])
area = linScale[:,0]*linScale[:,1]+linScale[:,0]*linScale[:,2]+linScale[:,1]*linScale[:,2]

shl = model['gaussian.shs'].shape
shl = shl[0]*shl[1]*shl[2]//(num_vertices)

def fullTraverse(starting, threshold):
    returnGaussians = torch.tensor([],dtype=torch.int32)
    gaussians = starting
    for level in range(0,args.to_level+1):
        flagKeep = torch.logical_or(area[gaussians] < threshold, model['tree.node_index'][gaussians] == -1)
        keptGaussians = gaussians[flagKeep]
        skippedGaussians = gaussians[~flagKeep]
        nextNodes = model['tree.node_index'][skippedGaussians]
        #print(level,"nodes:",nextNodes)
        gaussians = model['tree.tree'][nextNodes].flatten()
        gaussians = gaussians[gaussians != -1] #empty node spots have -1
        #print(level,"gaussians:",gaussians)
        returnGaussians = torch.cat((returnGaussians,keptGaussians),0)

        if level == args.to_level: #note: requires coherent starting level of 0
            returnGaussians = torch.cat((returnGaussians,skippedGaussians),0)
            break
    return returnGaussians

def traverse(starting, threshold):
    addGaussians = torch.tensor([],dtype=torch.int32)
    gaussians = starting

    #don't keep any from first iteration, because those are also in the last level
    flagKeep = torch.logical_or(area[gaussians] < threshold, model['tree.node_index'][gaussians] == -1)
    skippedGaussians = gaussians[~flagKeep]
    nextNodes = model['tree.node_index'][skippedGaussians]
    #print(level,"nodes:",nextNodes)
    gaussians = model['tree.tree'][nextNodes].flatten()
    gaussians = gaussians[gaussians != -1] #empty node spots have -1
    removeGaussians = skippedGaussians.detach().clone()

    while len(skippedGaussians) > 0:
        flagKeep = torch.logical_or(area[gaussians] < threshold, model['tree.node_index'][gaussians] == -1)
        keptGaussians = gaussians[flagKeep]
        skippedGaussians = gaussians[~flagKeep]
        nextNodes = model['tree.node_index'][skippedGaussians]
        #print(level,"nodes:",nextNodes)
        gaussians = model['tree.tree'][nextNodes].flatten()
        gaussians = gaussians[gaussians != -1] #empty node spots have -1
        #print(level,"gaussians:",gaussians)
        addGaussians = torch.cat((addGaussians,keptGaussians),0)

    return addGaussians, removeGaussians #discard gaussians that were in the last level

def to_np():
    global full
    #[r1,g1,b1,r2,g2,b2,r3,g3,b3] -> [r1,r2,r3,g1,g2,g3,b1,b2,b3]
    match shl:
        case 0:
            sh = torch.empty((num_vertices,0))
        case 9:
            sh = torch.reshape(model['gaussian.shs'],(num_vertices,9))[:,torch.tensor([0, 3, 6, 1, 4, 7, 2, 5, 8])]
        case 24:
            sh = torch.reshape(model['gaussian.shs'],(num_vertices,9))[:,torch.tensor([0, 3, 6, 9, 12, 15, 18, 21, 1, 4, 7, 10, 13, 16, 19, 22, 2, 5, 8, 11, 14, 17, 20, 23])]
        case 45:
            sh = torch.reshape(model['gaussian.shs'],(num_vertices,45))[:,torch.tensor([0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44])]
        case _:
            raise Exception("Invalid SH")
    full = torch.cat((model['gaussian.xyz'],
                    model['gaussian.colors'],
                    sh,
                    torch.reshape(model['gaussian.opacity'],(num_vertices,1)),
                    model['gaussian.scaling'],
                    model['gaussian.rotation']),1).numpy()

def output_ply(index: int, gaussians: torch.tensor):
    global full
    if full is None:
        to_np()
    shh = ""
    for x in range(3):
        for y in range(shl//3):
            shh += f"property float f_rest_{15*x+y}\n"
    header = f'''ply
format binary_little_endian 1.0
element vertex {len(gaussians)}
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
{shh}property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
'''

    with open(outputPath+f"/{index}.ply", "wb") as f:
        #f.write(header.encode("utf-8") + full[gaussians].tobytes()) #gaussians.numpy()
        f.write(full[gaussians].tobytes())
    #full = model['gaussian.scaling'].numpy()
    #with open(outputPath+f"/{index}.ply", "w") as f:
    #    output = []
    #    for i in range(100000):
    #        output.append(str(full[i])+"\n")
    #    f.write("".join(output))

def kppinit(gaussians: torch.tensor, clusters: int): #kmeans++ initialization
    from random import randint, random
    points = [model['gaussian.xyz'][gaussians[randint(0,len(gaussians)-1)]]] #start with one random point
    for _ in range(clusters - 1):
        #get minimum distance to points
        distances = torch.full((len(gaussians),), float('inf'), dtype=torch.float32)
        for point in points:
            distances = torch.min(distances, torch.sum((model['gaussian.xyz'][gaussians] - point)**2,1)**0.5) 
        #pick point weighted by distances
        threshold = random()*torch.sum(distances)
        new = torch.argmax((torch.cumsum(distances,0) > threshold)*1)-1 #probably slow, finds the index of the cumulative distance directly under the threshold
        points.append(model['gaussian.xyz'][gaussians[new]])
    return points

def kmeans(gaussians: torch.tensor, clusters: int, t: float = 0.): #t: threshold for convergence
    means = kppinit(gaussians, clusters)
    #print(means)
    assignment = torch.zeros((len(gaussians),),dtype=torch.int32)
    d = len(gaussians)
    while d/float(len(gaussians)) > t:
        #assign gaussians to closest means
        assignmentBefore = assignment.detach().clone()
        distances = torch.full((len(gaussians),), float('inf'), dtype=torch.float32)
        for i in range(len(means)):
            dist_new = torch.sum((model['gaussian.xyz'][gaussians] - means[i])**2,1)**0.5
            flag_new = dist_new < distances
            assignment[flag_new] = i
            distances = torch.min(distances, dist_new)
        #calculate new means
        for i in range(len(means)):
            means[i] = torch.mean(model['gaussian.xyz'][gaussians[assignment == i]],0)
        #check for difference
        d = torch.sum(assignmentBefore != assignment)
        #print(means,d)
    
    #returns: {sub chunk: gaussians, sub chunk: gaussians, etc}
    global chunk_i
    out = {}
    for i in range(len(means)):
        chunk_i += 1
        out[chunk_i] = {'center':means[i],'gaussians':gaussians[assignment == i]}
    return out

if args.f:
    allGaussians = fullTraverse(model['tree.root_index'],args.q)
    print(allGaussians.size())
    output_ply(1,allGaussians)
elif args.nt:
    output_ply(1,[i for i in range(num_vertices)])
else:
    #Parameters
    targetnum = 10000
    error = 2000
    split = 4
    kmeans_error = .01

    #gaussiansNextLevel = torch.tensor([],dtype=torch.int32)
    #gaussiansLastLevel = model['tree.root_index']

    starting_gaussians = model['tree.root_index']
    firstSplit = round(len(starting_gaussians)/float(targetnum))
    levels = [{}] #[level 1, level 2], level: {mean: gaussians, mean: gaussians, mean: gaussians}
    chunk_i = 0
    levels[0] = {0:kmeans(starting_gaussians, firstSplit, kmeans_error)} #split first level, give it the same structure as others roughly
    toRemove = [{}]
    #levels structure: [level: {meta chunk:{sub chunk:{splitThreshold: float, center:[center], gaussians:gaussians}}}]
    #to_remove structure: [level: {meta chunk: {parent: parent chunk id, remove: gaussians}}]

    for subChunk in levels[0][0]:
        levels[0][0][subChunk]['splitThreshold'] = -1 #temporary, changes later in code

    maxSA = area.max()
    needsMore = True
    level = 1
    while needsMore:
        levels.append({})
        toRemove.append({})
        needsMore = False
        print(f"\n\n----> Level {level}",end="")
        for metaChunk in levels[level-1]:
            has_children = False
            for subChunk in levels[level-1][metaChunk]:
                if 'splitThreshold' in levels[level-1][metaChunk][subChunk]: #splitThreshold is used to check if there is potential to split
                    has_children = True
            if has_children:
                print(f"\n--> metaChunk {metaChunk}",end="")
                for subChunk in levels[level-1][metaChunk]: #the actual loop
                    #don't actually have to check for splittability individually because handling individual sub-chunks without more gaussians is done in the next iteration
                    #traverse
                    canSplit = False
                    add, remove = traverse(levels[level-1][metaChunk][subChunk]['gaussians'],0) #maximum possible number of gaussians in the area
                    num = len(add)
                    if num != 0:
                        if num > targetnum + error: #if the maximum is too much, find an appropriate value with a binary search, else use current
                            needsMore = True #if any cell is leaving out gaussians, another level will be needed
                            canSplit = True
                            low = 0
                            high = maxSA
                            while num < targetnum - error or num > targetnum + error: #while number is not within error, continue search
                                splitThreshold = low*.5+high*.5
                                add, remove = traverse(levels[level-1][metaChunk][subChunk]['gaussians'], splitThreshold)
                                num = len(add)
                                if num > targetnum:
                                    low = splitThreshold #if too many gaussians, increasing low will increase the size threshold, so less gaussians will be found
                                else:
                                    high = splitThreshold
                                if abs(low - high)<1e-8: #prevent hangs
                                    break
                        toRemove[level][subChunk] = {'parent':metaChunk, 'gaussians':remove} #remove gaussians from parent that aren't in child

                        #normally, a level has gaussians larger than the size of splitThreshold, and the next level has gaussians under that size.
                        #splitThreshold of level X should roughly equal the minimum splittable gaussian in level X and the maximum gaussian in level X+1
                        if level == 1: #find actual split thresholds for first level subChunks, equal to the max area in second level subChunks
                            levels[0][0][subChunk]['splitThreshold'] = torch.max(area[add])
                        #the first level is unique as the only non-traversed level, so thresholds across subchunks can differ

                        if canSplit:
                            levels[level][subChunk] = kmeans(add,split,kmeans_error)
                            print(f"\nLevel {level}, metaChunk {metaChunk}, subChunk {subChunk}, {num} gaussians: ",end="")
                            for newSub in levels[level][subChunk]:
                                levels[level][subChunk][newSub]['splitThreshold'] = splitThreshold # can probably split, checks in next level 
                                print(f"{len(levels[level][subChunk][newSub]['gaussians'])} (group {newSub})",end=", ")
                        else: #skip dividing the group
                            chunk_i += 1
                            mean = torch.mean(model['gaussian.xyz'][add],0)
                            levels[level][subChunk] = {chunk_i:{'center':mean,'gaussians':add}}
                            print(f"\nLevel {level}, metaChunk {metaChunk}, subChunk {subChunk}, {num} gaussians, leaf node!",end="")
                    else:
                        del levels[level-1][metaChunk][subChunk]['splitThreshold'] # previous code assumes if one can split all can split, here we have actually checked. Also works on first level
                        print(f"\nLevel {level}, Meta-chunk {metaChunk}, subChunk {subChunk}, no gaussians!",end="")
        level += 1
    print("")
    for level in range(len(levels)):
        print(f"exporting level {level}")
        for metaChunk in levels[level]:
            gaussians = torch.tensor([],dtype=torch.int32)
            for subChunk in levels[level][metaChunk]:
                gaussians = torch.cat((gaussians,levels[level][metaChunk][subChunk]['gaussians']))
            output_ply(metaChunk,gaussians)
            with open(outputPath+f"/{metaChunk}_indices", "wb") as f:
                f.write(gaussians.numpy().tobytes())
        for chunk in toRemove[level]:
            with open(outputPath+f"/for_{chunk}_remove_from_{toRemove[level][chunk]['parent']}", "wb") as f:
                f.write(toRemove[level][chunk]['gaussians'].numpy().tobytes())
            