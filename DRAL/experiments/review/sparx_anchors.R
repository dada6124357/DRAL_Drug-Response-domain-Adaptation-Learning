# SpaRx simulation branch, Seurat anchors. Names and matrix rows have identical order.
args <- commandArgs(trailingOnly=TRUE)
suppressPackageStartupMessages(library(Seurat))
set.seed(42)
con <- file(args[1],open="rb")
dims <- readBin(con, integer(), n=2)
counts <- matrix(readBin(con, numeric(), n=prod(dims),size=4),nrow=dims[2])
close(con)
rownames(counts) <- paste0("G",seq_len(nrow(counts)))
colnames(counts) <- paste0("C",seq_len(ncol(counts)))
obj <- CreateSeuratObject(counts=counts,project="1",assay="Data1",min.cells=0,min.features=0)
obj <- NormalizeData(obj,verbose=FALSE)
obj <- FindVariableFeatures(obj,selection.method="vst",nfeatures=2000,verbose=FALSE)
obj <- ScaleData(obj,features=rownames(obj),verbose=FALSE)
n <- ncol(counts)
obj <- RunPCA(obj,features=rownames(obj),npcs=min(50,n-2),verbose=FALSE)
a <- FindIntegrationAnchors(object.list=list(obj,obj),k.anchor=5,dims=seq_len(min(30,n-2)),
    k.filter=min(200,n-1),k.score=min(30,n-2),verbose=FALSE)@anchors
edges <- a[a[,4]==1 & a[,3]>0,1:2,drop=FALSE]
stopifnot(nrow(edges)>0,min(edges)>0,max(edges)<=n)
write.table(edges-1,file=args[2],row.names=FALSE,col.names=FALSE,sep=",")
