# collect.sh WD R : copy OpenCompass outputs of work dir WD into run dir R; append task logs to R/run.log
WD=$1; R=$2; mkdir -p $R/results
D=$(ls -d $WD/2* 2>/dev/null | tail -1)
if [ -n "$D" ]; then
  for s in predictions results summary configs; do [ -d $D/$s ] && cp -r $D/$s $R/results/; done
  [ -d $D/logs ] && cp -r $D/logs $R/results/logs
  { echo; echo "=================== OpenCompass task logs ($D/logs), appended by collect.sh ==================="
    for f in $(find $D/logs -type f 2>/dev/null | sort); do echo "----- $f"; cat $f; done; } >> $R/run.log
fi
